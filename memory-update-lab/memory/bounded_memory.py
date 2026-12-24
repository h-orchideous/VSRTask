"""Compact only routine scene backgrounds before publishing a batch's single memory."""
from copy import copy
from time import perf_counter

from memory.memory_pipeline import LAYOUT, require_text, semantic_memory
from memory import scene_subtitles, scene_timeline


COMPRESSION_PROMPT = """Condense ordinary backgrounds in this video memory to fit the requested token budget.
First identify exceptions that cannot be reconstructed from a room description. Scan every scene,
including names and the content of observations under other objects. Return a short protect list:
- keep_entities: exact keys for distinctive subjects, brief appearances, concrete changes of location
  or state, and returns. Preserve all their dated evidence across every relevant scene. Include the
  landmark key if its observation describes the subject. Check for named figures, unusual portable
  objects, people and animals. Repeated static furnishings are ordinary background.
- keep_events: exact IDs for meaningful actions, interactions or outcomes. A plain walkthrough
  or a list of visible furniture is ordinary. Do not copy an inventory into the protect list.
List only scenes with exceptional records. Empty lists are allowed. All protected records,
the global account and the dated change log are automatically retained.

Then choose scenes with ordinary details to condense. Start with older static views and repeated
layouts. For each, write ONE brief factual sentence replacing its ordinary background inventory.
A mixed scene can be condensed too because its protected evidence survives. Never invent a fact.
Continue proposing scenes until enough tokens can be saved. Use only this memory and return JSON."""

COMPRESSION_FORMAT = """{"protect":[{"scene":"exact name","keep_entities":["exact exceptional entity key"],
"keep_events":[]}],"compress":[{"scene":"exact name","sentence":"One sentence about the setting."}]}
Use an empty protect array if all details are ordinary. Use only candidate scenes. List each scene
at most once per array. No abbreviations or newlines. Use exact names and IDs from memory."""

REVIEW_PROMPT = """The first draft overestimated which background details require full records.
Review the remaining inventory. Explicitly select ONLY ordinary, static entities and plain
camera walkthrough events to absorb into one short factual sentence per room. Start with rooms
containing common furniture and layout details. The named records will be replaced by the sentence.
Unlisted records are retained. Omit any distinctive subject, isolated unusual sighting, real action,
change, or a landmark whose observations mention these. A repeated view of unchanged furniture
is routine. Check each scene in turn and combine enough routine records to reach the budget.
Preserve the setting of an earlier summary on revisits. Do not invent details. Return JSON only."""

REVIEW_FORMAT = """{"compress":[{"scene":"exact name","sentence":"One short sentence.",
"ordinary_entities":["exact key"],"ordinary_events":["exact event ID"]}]}
Specify the ordinary items absorbed by the sentence. Use empty arrays if needed.
Do not include important exceptions in the arrays. No abbreviations or newlines."""

SHORTEN_PROMPT = """Fit the video memory in budget by rewriting only background descriptions.
Use short noun phrases for the setting. Aim for 6 to 10 words per caption. Remove filler, articles,
and details duplicated by events, entities, changes, global summary or the scene key. These records
are kept in full. Preserve unique information and spatial anchors in the caption. Never copy the old
description, merge scenes or invent facts. Continue through all scenes until enough tokens are saved."""

SHORTEN_FORMAT = """{"compress":[{"scene":"exact name","sentence":"Concise setting caption."}]}
Use each candidate scene at most once. Write terse captions of 6 to 10 words. No newlines."""


class MemoryCapacityError(ValueError):
    """A complete, safe candidate could not be represented under the configured cap."""


def protected_records(result, memory, candidates):
    if not isinstance(result, dict) or not isinstance(result.get("protect"), list):
        raise ValueError("Expected an array of protected scene records")
    selected = {}
    for item in result["protect"]:
        require_text(item, "scene")
        name = item["scene"]
        if name in selected or name not in candidates:
            raise ValueError("Unknown or repeated protected scene")
        scene = memory["scenes"][name]
        for key, valid in (("keep_entities", scene["entities"]),
                           ("keep_events", {e["id"] for e in scene["events"]})):
            ids = item.get(key)
            if (not isinstance(ids, list) or any(not isinstance(i, str) or i not in valid for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError(f"Invalid {key} for {name}")
        selected[name] = item
    return selected


def checked_plan(result, memory, candidates, *, review=False, descriptions_only=False):
    if not isinstance(result, dict) or not isinstance(result.get("compress"), list):
        raise ValueError("Expected a list of scene summaries")
    if not review and not descriptions_only:
        protected_records(result, memory, candidates)
    seen = set()
    for item in result["compress"]:
        require_text(item, "scene", "sentence")
        name = item["scene"]
        if name in seen or name not in candidates:
            raise ValueError("Expected a distinct existing scene")
        seen.add(name)
        if any(c in item["sentence"].strip()[:-1] for c in ".!?。！？\n\r"):
            raise ValueError("Expected one background sentence")
        if review and not descriptions_only:
            for field, valid in (("ordinary_entities", memory["scenes"][name]["entities"]),
                                 ("ordinary_events", {e["id"] for e in memory["scenes"][name]["events"]})):
                refs = item.get(field)
                if not isinstance(refs, list) or len(set(refs)) != len(refs) or not set(refs).issubset(valid):
                    raise ValueError(f"Invalid {field} for {name}")
    return result


def with_protection(item, records):
    choice = dict(item)
    for key in ("keep_entities", "keep_events"):
        choice[key] = {ref for record in records if record["scene"] == item["scene"]
                       for ref in record[key]}
    return choice


def compact_scene(scene, choice):
    """Copy retained records exactly, including links from a kept entity to its event."""
    keep = set(choice.get("keep_entities", []))
    entities = {k: v for k, v in scene["entities"].items() if k in keep or v.get("instance_id")}
    ids = set(choice.get("keep_events", []))
    ids.update(obs["event_id"] for ent in entities.values() for obs in ent["observations"]
               if "event_id" in obs)
    events = [e for e in scene["events"] if e["id"] in ids]
    if not ids.issubset({e["id"] for e in events}):
        raise ValueError("Dangling evidence link in scene")
    return dict(description=choice["sentence"].strip(), events=events, entities=entities)


def apply_choice(memory, item):
    name = item["scene"]
    scene = memory["scenes"][name]
    if "ordinary_entities" in item:
        item = dict(item, keep_entities=set(scene["entities"]).difference(item["ordinary_entities"]),
                    keep_events={e["id"] for e in scene["events"]}.difference(item["ordinary_events"]))
    compact = compact_scene(scene, item)
    return dict(memory, scenes={**memory["scenes"], name: compact})


def apply_proposal(memory, item, protected, descriptions_only):
    if descriptions_only:
        name = item["scene"]
        scene = dict(memory["scenes"][name], description=item["sentence"].strip())
        return dict(memory, scenes={**memory["scenes"], name: scene})
    return apply_choice(memory, with_protection(item, protected))


def plan_stopper(model, request):
    """Stop decoding further proposals once the proposed memory fits. No live state is edited."""
    def enough(items, protected):
        trial = request["memory"]
        for item in items:
            trial = apply_proposal(trial, item, protected, request.get("descriptions_only", False))
        return model.count_tokens(trial) <= request["budget_tokens"]
    return enough


def fit_memory(model, candidate, budget, start=0):
    """Use actual tokenizer counts after each replacement. Never truncate or split JSON."""
    if not budget:
        return candidate, None
    size = model.count_tokens(candidate)
    stats = dict(budget=budget, before_tokens=size, after_tokens=size, scenes=[], calls=[])
    if size <= budget:
        return candidate, stats
    current = candidate
    for prompt, template in ((COMPRESSION_PROMPT, COMPRESSION_FORMAT), (REVIEW_PROMPT, REVIEW_FORMAT),
                             (SHORTEN_PROMPT, SHORTEN_FORMAT)):
        shorten = prompt == SHORTEN_PROMPT
        sizes = {}
        for name, scene in current["scenes"].items():
            if shorten:
                if scene["description"]:
                    blank = dict(scene, description="")
                    sizes[name] = size - model.count_tokens(dict(current, scenes={**current["scenes"], name: blank}))
                continue
            if not (scene["entities"] or scene["events"]):
                continue
            # Count the entire serialized difference, including the scene key and delimiters.
            others = current["scenes"].copy()
            del others[name]
            sizes[name] = size - model.count_tokens(dict(current, scenes=others))
        if not sizes:
            continue
        if shorten and sum(sizes.values()) < size - budget:
            # Even blank descriptions would not save enough. Preserve the candidate.
            blank = {name: dict(scene, description="") for name, scene in current["scenes"].items()}
            if model.count_tokens(dict(current, scenes=blank)) > budget:
                break
        request = dict(memory_layout=LAYOUT, memory=current, start=start,
                       current_tokens=size, budget_tokens=budget, excess_tokens=size-budget,
                       candidate_scene_tokens=sizes)
        if shorten:
            request["descriptions_only"] = True
        elif prompt == COMPRESSION_PROMPT:
            request.update(scope="routine scenes", prior_protection=[])
        def validate(obj):
            plan = checked_plan(obj, current, sizes, review=prompt == REVIEW_PROMPT, descriptions_only=shorten)
            if shorten:
                trial = current
                tokens = size
                for item in plan["compress"]:
                    proposal = apply_proposal(trial, item, [], True)
                    proposed_size = model.count_tokens(proposal)
                    if proposed_size < tokens:
                        trial, tokens = proposal, proposed_size
                if tokens > budget:
                    raise ValueError(f"Captions saved {size-tokens} tokens, need {size-budget}. "
                                     "Use shorter setting phrases and avoid repeating listed items.")
            return plan

        result = model.ask(prompt, request, template=template, validate=validate)
        protected = result.get("protect", [])
        stats["calls"].append(dict(model.last_timing, proposed_scenes=len(result["compress"]),
                                   descriptions_only=shorten, input_memory_tokens=size))
        for item in result["compress"]:
            name = item["scene"]
            trial = apply_proposal(current, item, protected, shorten)
            new_size = model.count_tokens(trial)
            if new_size >= size:
                continue
            current, size = trial, new_size
            if name not in stats["scenes"]:
                stats["scenes"].append(name)
            stats["after_tokens"] = size
            if size <= budget:
                return current, stats
    raise MemoryCapacityError(f"After condensing {stats['scenes']}, {size} tokens still exceed "
                              f"the {budget} token limit. Previous memory is intact.")


def publish_batch(model, memory, decision, start, end, budget, *, subtitle_clips=(), timeline=None):
    """Stage an edit privately, publish only a verified candidate, and retain the old cursor on failure."""
    started = perf_counter()
    draft = copy(memory)
    draft.data = semantic_memory(memory.data)
    ids = draft.update(decision, start, end)
    draft.data, stats = fit_memory(model, draft.data, budget, start)
    if "layers" in decision:
        draft.data = scene_subtitles.attach(memory.data, draft.data, subtitle_clips,
                                           decision["scene_spans"], start, end)
    elif timeline is not None:
        draft.data = scene_timeline.attach(memory.data, draft.data, timeline, decision["scene_spans"])
    elif subtitle_clips or "subtitles" in memory.data:
        draft.data["subtitles"] = [*memory.data.get("subtitles", []), *subtitle_clips]
    if stats and stats["scenes"] and draft.last_event:
        events = draft.data["scenes"][draft.last_event["scene"]]["events"]
        if not any(e["id"] == draft.last_event["event_id"] for e in events):
            draft.last_event = None
    memory.data, memory.last_frame, memory.last_event = draft.data, draft.last_frame, draft.last_event
    seconds = perf_counter() - started
    if stats:
        seconds -= sum(call.get(k, 0) for call in stats["calls"] for k in
                       ("setup_s", "prepare_s", "generate_decode_s", "retry_s", "validation_s"))
    return ids, stats, max(0, seconds)
