"""One batch of independent visual comparisons, then one chronological text edit."""
from itertools import islice
from memory import layered, scene_timeline, videoledger_prompts
from memory.bounded_memory import publish_batch

from memory.memory_feedback import CLIP_FRAMES, DECISION_FORMAT, MEMORY_EDIT_RULES
from memory.memory_pipeline import (COVERAGE, LAYOUT, checked_clip_decision, coverage_choices,
                                    require_text, semantic_memory)


UPDATE_MODE = "first_clip_then_batched_vlgrad"
INITIAL_COVERAGE = """This is the first clip. The memory is empty. Coverage must be NOT_COVERED.
Initialize the memory from this clip's evidence. Do not claim any previous sightings."""
GRADIENT_PROMPT = """Compare this clip with the frozen video memory. Other clips in this batch
cannot see your observations. Return short visual feedback, not a memory rewrite.
Use NOT_COVERED for empty memory or a new situation, PARTIALLY_COVERED for missing or changed facts,
FULLY_COVERED when already represented, CONFLICT for ambiguous or contradictory evidence only.
Explain what differs or is already covered. Give dated evidence in chronological order, including
key states on entry and exit even on a FULLY_COVERED revisit. Another clip may show an intervening change.
Describe the scene, meaningful actions, interactions, outcomes and changes in people or objects.
Preserve distinctive names, appearances, exact locations relative to landmarks, and brief sightings.
Use absolute frame labels from this clip. Group simultaneous facts in natural language. Give a stable
fact once, then note changes and returns. Never enumerate identical frames or infer unseen movement.
Memory intervals are inclusive. Supply a nonempty evidence list. Return only this JSON shape:
{"coverage":"LABEL","feedback":"brief comparison","evidence":[{"frame":INTEGER,"fact":"visible evidence"}]}"""

OPTIMIZER_PROMPT = """Use only the ordered visual feedback in vlgrads and the frozen memory.
The feedback entries are independent comparisons with the SAME pre-batch memory. Read them in frame
order as a single chronological sequence. Evaluate coverage for the whole sequence. Even FULLY_COVERED
clips can show a return to an earlier state after a change. Preserve such transitions and revisits.
Merge overlapping descriptions, keep distinct instances separate and retain uncertainty.
Use only frame numbers explicitly cited in evidence for all new dates. Do not infer unseen actions.
Write ONE structured edit for the batch. There are no images in this step.
""" + MEMORY_EDIT_RULES


def clip_groups(stream, size):
    if size < 1:
        raise ValueError("Expected a positive batch size")
    iterator = iter(stream)
    # Commit the first clip before even decoding a second clip.
    if first := list(islice(iterator, 1)):
        yield first
    while group := list(islice(iterator, size)):
        yield group


def validate_gradients(rows, start, *, scenes=None):
    if not rows:
        raise ValueError("Empty feedback batch")
    labels = COVERAGE if scenes is None else coverage_choices(scenes)
    frames = set()
    for i, row in enumerate(rows):
        end = row["end"]
        if (row["start"] != start or not start <= end < start + CLIP_FRAMES
                or (i < len(rows) - 1 and end != start + CLIP_FRAMES - 1)):
            raise ValueError("Nonconsecutive clip ranges")
        require_text(row, "feedback")
        if row["coverage"] not in labels:
            raise ValueError(f"Expected coverage in {labels} for the frozen memory")
        if not isinstance(row["evidence"], list) or not row["evidence"]:
            raise ValueError("Expected coverage and dated evidence per clip")
        previous = start - 1
        for evidence in row["evidence"]:
            require_text(evidence, "fact")
            frame = evidence["frame"]
            if type(frame) is not int or not start <= frame <= end:
                raise ValueError("Evidence frame outside its source clip")
            if "end_frame" in evidence:
                last = evidence["end_frame"]
                if type(last) is not int or not previous < frame <= last <= end:
                    raise ValueError("Invalid or overlapping evidence interval")
                frames.add(last)
                previous = last
            frames.add(frame)
        start = end + 1
    return frames


def evaluate_group(model, memory, group, *, subtitle_index=None):
    version = getattr(model, "prompt_version", "v2")
    aligned = version in scene_timeline.VERSIONS
    rows, timing = model.evaluate_clips(group, semantic_memory(memory.data))
    if len(rows) != len(group):
        raise ValueError("Expected one feedback record per clip")
    subtitle_clips = []
    for row, (start, images, seconds) in zip(rows, group):
        row.update(start=start, end=start + len(images) - 1, images=len(images), decode_s=seconds)
        if version != layered.VERSION:
            row["evidence"].sort(key=lambda item: item["frame"])
        if subtitle_index is not None:
            cues = [dict(c, frame=f) for f in range(start, row["end"] + 1) for c in subtitle_index.get(f, ())]
            subtitle_clips.append(dict(start_frame=start, end_frame=row["end"], cues=cues))
        elif "subtitle_cues" in getattr(images[0], "info", {}):
            cues = [dict(cue, frame=start+i) if aligned else cue for i, image in enumerate(images)
                    for cue in image.info["subtitle_cues"]]
            subtitle_clips.append(dict(start_frame=start, end_frame=row["end"], cues=cues))
    validate_gradients(rows, memory.last_frame + 1, scenes=memory.data["scenes"])
    return dict(clips=rows, evaluator=timing, subtitle_clips=subtitle_clips)


def commit_group(model, memory, pending):
    rows = pending["clips"]
    frames = validate_gradients(rows, memory.last_frame + 1, scenes=memory.data["scenes"])
    start, end = rows[0]["start"], rows[-1]["end"]
    gradients = [{key: row[key] for key in ("start", "end", "coverage", "feedback", "evidence")}
                 for row in rows]
    history = semantic_memory(memory.data)
    data = dict(memory_layout=LAYOUT, memory=history, start=start, end=end, vlgrads=gradients)
    instruction = OPTIMIZER_PROMPT
    template = DECISION_FORMAT
    subtitles = pending.get("subtitle_clips", [])
    version = getattr(model, "prompt_version", "v2")
    timeline = None
    if version in scene_timeline.VERSIONS:
        if version == layered.VERSION:
            instruction, template = layered.EDITOR, layered.FORMAT
            if history["scenes"]:
                instruction += layered.REVIEW + layered.time_boundary(start, end)
                data["frozen_memory_through_frame"] = start - 1
                template = layered.REVIEW_FORMAT
            data["memory_layout"] = layered.LAYOUT
            for grad, row in zip(gradients, rows):
                layered.validate(row, history["scenes"])
                grad["layers"] = row["layers"]
                grad["evidence"] = layered.compact_evidence(row["evidence"])
            frames = layered.editor_frames(gradients)
        else:
            timeline = scene_timeline.batch_timeline(rows, subtitles)
            instruction, template = scene_timeline.EDITOR, scene_timeline.FORMAT
            cues = {r["start_frame"]: [c["text"] for c in r["cues"]] for r in timeline if r["cues"]}
            for grad in gradients:
                grad["evidence"] = [dict(e, subtitles=cues[e["frame"]]) if e["frame"] in cues else e
                                    for e in grad["evidence"]]
    elif version == videoledger_prompts.VERSION:
        instruction = videoledger_prompts.EDITOR + MEMORY_EDIT_RULES
    if not memory.data["scenes"]:
        instruction += "\n" + INITIAL_COVERAGE + "\nInitialize the global summary and scenes from the ordered evidence."
    def validate(obj):
        if version in scene_timeline.VERSIONS:
            edit = scene_timeline.validate_edit(obj, start, end, history, frames | {start})
            if version == layered.VERSION:
                return layered.validate_writes(edit, obj, history["scenes"], gradients)
            return edit
        return checked_clip_decision(obj, start, end, history)

    decision = model.ask(instruction, data, template=template, validate=validate, evidence_frames=frames)
    optimizer = model.last_timing
    existing = {e["id"] for scene in memory.data["scenes"].values() for e in scene["events"]}
    ids, compression, local_s = publish_batch(
        model, memory, decision, start, end, model.options.memory_token_budget, subtitle_clips=subtitles,
        timeline=timeline)
    changed = bool(decision["scenes"] or decision["global_summary"] or decision["change_log"])
    return dict(start=start, end=end, size=len(rows), coverage=decision["coverage"],
                **(dict(layers=decision["layers"], layer_basis=decision["layer_basis"])
                   if version == layered.VERSION else {}),
                **(dict(scene_spans=decision["scene_spans"]) if version in scene_timeline.VERSIONS else {}),
                **(dict(timeline_observations=len(timeline)) if timeline is not None else {}),
                subtitle_count=sum(len(clip["cues"]) for clip in subtitles),
                summary_update=decision["global_summary"],
                summary_ignored_on_skip=decision.get("summary_ignored_on_skip", False),
                reason=decision["reason"], outcome="committed" if changed else "skipped",
                overview_updated=bool(decision["global_summary"]), event_ids=ids,
                added_event_ids=[key for key in ids if key not in existing],
                revised_event_ids=[key for key in ids if key in existing],
                memory_s=local_s, evaluator=pending["evaluator"],
                optimizer=optimizer, compression=compression)
