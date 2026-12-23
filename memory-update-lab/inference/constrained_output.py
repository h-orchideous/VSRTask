"""Independent greedy JSON decoders for visual feedback, memory edits and VSR QA.

The VLM scores all content. A candidate token must leave a valid prefix, including
when it spans several closing brackets. QA additionally checks cited evidence
and frame order. No reference answers enter here.
"""
from copy import copy
import json

from memory.memory_pipeline import coverage_choices
from evaluation.temporal_qa import allowed_answers, cited_places, order_costs

# Fixed field order follows DECISION_FORMAT. The dictionaries keyed by names
# are open-ended. A list of observations may contain any number of changes.
FIELDS = {
    "gradient": ("coverage", "feedback", "evidence"),
    "sighting": ("frame", "fact"),
    "decision": ("coverage", "reason", "global_summary", "change_log", "scenes"),
    "scene": ("description", "events", "entities"),
    "event": ("id", "start_frame", "end_frame", "event", "phases"),
    "phase": ("start_frame", "end_frame", "summary"),
    "entity": ("description", "observations"),
    "observation": ("frame", "aspect", "relation", "reference"),
    "change": ("frame", "change"),
    "temporal": ("sightings", "answer"),
    "citation": ("evidence_id", "place"),
    "compression": ("protect", "compress"),
    "review": ("compress",),
    "shorten": ("compress",),
    "short_scene": ("scene", "sentence"),
    "protection": ("scene", "keep_entities", "keep_events"),
}
MAP = {"scenes": "scene", "entities": "entity", "phases": "phase"}
ARRAY = {"evidence": "sighting", "change_log": "change", "events": "event",
         "observations": "observation", "sightings": "citation", "compress": "short_scene", "protect": "protection",
         "keep_entities": None, "keep_events": None, "ordinary_entities": None, "ordinary_events": None}


def repeated_sentence_suffix(text):
    """Detect adjacent identical sentences or cycles within a single prose field."""
    # Work only at a sentence boundary. Require a long verbatim suffix so
    # repeated names, punctuation and similar but distinct states survive.
    if len(text) < 80 or text[-1] not in ".!?。！？":
        return False
    last = text[-40:]
    end = len(text)
    previous = text.rfind(last, 0, end - len(last))
    while previous >= 0:
        size = end - previous - len(last)
        if 2 * size > end + 1:
            break
        # Leading whitespace before the second copy can be absent at offset 0.
        suffix = text[-size:]
        earlier = text[:-size]
        if earlier.endswith(suffix) or earlier == suffix.lstrip():
            return True
        previous = text.rfind(last, 0, previous + len(last) - 1)
    return False


def repeated_event_cycle(events, owners):
    """Detect exact repeated runs of new events, ignoring only local handles."""
    if len(events) < 3 or events[-1]["id"] in owners:
        return False
    for period in range(1, len(events) // 2 + 1):
        if events[-1]["start_frame"] != events[-1-period]["start_frame"]:
            continue
        count = 2 if period == 1 else period
        if all(a["id"] not in owners and b["id"] not in owners and
               dict(a, id=None) == dict(b, id=None)
               for a, b in zip(events[-count:], events[-count-period:-period])):
            return True
    return False


class Prefix:
    """Copy-on-write parser. A rejected token leaves the accepted prefix intact."""

    def __init__(self, data):
        self.start, self.end = data.get("start"), data.get("end")
        self.prior = data["memory"]["scenes"]
        self.owners = {e["id"]: name for name, s in self.prior.items() for e in s["events"]}
        self.stack = []
        self.root = data.get("schema", "decision")
        if self.root == "temporal":
            self.timeline, self.orders = data["timeline"], data["orders"]
        if self.root in ("compression", "review", "shorten"):
            self.candidates = data["candidates"]
            self.enough = data.get("enough")
            self.budget_met = False
        self.allowed = data.get("evidence_frames")
        self.mode = "value"
        self.buf = ""
        self.space = 0
        self.escaped = False
        self.close_repeat = False
        self.repeat_stops = 0

    def _scope(self, name):
        return next((row for kind, row, _ in reversed(self.stack) if kind == name), {})

    def _skip(self):
        return self._scope("decision").get("coverage") in ("FULLY_COVERED", "CONFLICT")

    def _links(self, frame):
        return [e["id"] for e in self._scope("scene")["events"]
                if e["start_frame"] <= frame <= e["end_frame"]]

    def _fields(self, kind, row):
        if self.root == "review" and kind == "short_scene":
            fields = ("scene", "sentence", "ordinary_entities", "ordinary_events")
            return [key for key in fields if key not in row][:1]
        required = [k for k in FIELDS[kind] if k not in row]
        options = required[:1]
        if kind == "entity" and "description" in row and "instance_id" not in row and required:
            options.append("instance_id")
        if (kind == "observation" and options == ["aspect"] and "event_id" not in row
                and self._links(row["frame"])):
            options.append("event_id")
        return options

    def _strings(self, kind, row, key):
        if self.mode == "key":
            return self._fields(kind, row) if kind in FIELDS else None
        if key == "coverage":
            return coverage_choices(self.prior)
        if kind == "event" and key == "id":
            # A permanent ID can only revise an event already in this scene.
            # Offer one fresh local handle at a time, with no event count limit.
            scene = self.stack[-4][2]
            used = {event["id"] for event in self._scope("events")}
            existing = [ref for ref, owner in self.owners.items() if owner == scene and ref not in used]
            index = 0
            while f"e{index}" in used or f"e{index}" in self.owners:
                index += 1
            return [*existing, f"e{index}"]
        if key == "event_id":
            return self._links(row["frame"])
        if key == "evidence_id":
            used = {item[key] for item in self._scope("sightings")}
            return [v for v in self.timeline if v not in used]
        if key == "place":
            return cited_places(self.timeline[row["evidence_id"]], self.orders["A"])
        if key == "answer":
            return allowed_answers(order_costs(row["sightings"], self.timeline, self.orders))
        if kind in ("short_scene", "protection") and key == "scene":
            field = "protect" if kind == "protection" else "compress"
            used = {item["scene"] for item in self._scope(field)}
            return [name for name in self.candidates if name not in used]
        if kind in ("keep_entities", "keep_events", "ordinary_entities", "ordinary_events"):
            return self._remaining_refs(kind, row)
        if key == "global_summary" and self._skip():
            return ("",)
        return None

    def _remaining_refs(self, kind, row):
        owner = "short_scene" if self.root == "review" else "protection"
        scene = self.prior[self._scope(owner)["scene"]]
        refs = scene["entities"] if kind.endswith("_entities") else [e["id"] for e in scene["events"]]
        return [ref for ref in refs if ref not in row]

    def _numbers(self, kind, row):
        first, last = self.start, self.end
        if kind == "phase":
            parent = self._scope("event")
            first, last = parent["start_frame"], parent["end_frame"]
        domain = range(row.get("start_frame", first), last + 1)
        return tuple(str(i) for i in domain if self.allowed is None or i in self.allowed)

    def _can_close(self, kind, row):
        if kind == "scenes":
            root = self._scope("decision")
            if self._skip() or (self.prior and (root["change_log"] or root["global_summary"].strip())):
                return True
            # read_scenes drops unchanged descriptions. An echo cannot be
            # the only edit. Allow a following scene instead of forcing the
            # model to invent an observation for the echoed scene.
            return any(scene["events"] or scene["entities"] or
                       scene["description"].strip() != self.prior.get(name, {}).get("description", "")
                       for name, scene in row.items())
        if row:
            return True
        if kind == "compress" and self.root in ("review", "shorten"):
            # Review at least one candidate. The model can still keep all of
            # its dated evidence by returning two empty ordinary-record lists.
            return False
        if kind in ("observations", "evidence"):
            return False
        if kind == "entities" and not self._scope("scene")["events"]:
            name = self.stack[-3][2]
            return name in self.prior and bool(self._scope("scene")["description"].strip())
        return True

    def _store(self, value):
        if not self.stack:
            self.mode = "done"
            return
        kind, row, key = self.stack[-1]
        if kind in ARRAY:
            row = row + [value]
            if kind == "compress" and self.enough:
                self.budget_met = self.enough(row, self._scope("compression").get("protect", []))
        else:
            row = {**row, key: value}
        self.stack[-1] = kind, row, None
        self.mode = "after"
        if kind == "events" and repeated_event_cycle(row, self.owners):
            self.mode = "event_loop"

    def _finish_string(self, value):
        kind, row, key = self.stack[-1]
        if self.is_key:
            if kind in MAP and value.strip() in FIELDS["decision"]:
                return False
            if not value.strip() or value in row:
                return False
            self.stack[-1] = kind, row, value
            self.mode = "colon"
        else:
            if key == "id":
                if value in self.owners and self.owners[value] != self.stack[-4][2]:
                    return False
                if any(e["id"] == value for e in self._scope("events")):
                    return False
            if key != "description" and not value.strip():
                if key != "global_summary" or not (self.prior or self._skip()):
                    return False
            self._store(value)
        return True

    def _char(self, ch):
        if self.mode == "event_loop":
            return True  # Finish this tokenizer token. The entire attempt will be discarded.
        if self.mode == "string":
            if (not self.is_key and self.stack[-1][2] == "sentence" and
                    self.buf.endswith((".", "!", "?", "。", "！", "？")) and ch != '"'):
                return False
            if self.close_repeat:
                if ch != '"':
                    return False
                self.close_repeat = False
                self.repeat_stops += 1
            if self.escaped:
                if ch not in '"\\/bfnrt':
                    return False
                self.escaped = False
            elif ch == '"':
                if self.options is not None and self.buf not in self.options:
                    return False
                return self._finish_string(json.loads('"' + self.buf + '"'))
            elif ch == '\\':
                self.escaped = True
            elif ord(ch) < 32:
                return False
            self.buf += ch
            if (not self.is_key and self.stack[-1][2] in
                    ("feedback", "fact", "reason", "global_summary", "event", "summary", "description", "change")
                    and repeated_sentence_suffix(self.buf)):
                self.close_repeat = True
            return self.options is None or any(v.startswith(self.buf) for v in self.options)
        if self.mode == "number":
            if ch in "0123456789":
                self.buf += ch
                return any(v.startswith(self.buf) for v in self.options)
            if self.buf not in self.options:
                return False
            self._store(int(self.buf))
        if ch in " \r\n\t":
            self.space += 1
            return self.space <= 16
        self.space = 0
        if self.mode == "done":
            return False
        if self.mode == "colon":
            self.mode = "value"
            return ch == ":"
        kind, row, key = self.stack[-1] if self.stack else (None, None, None)
        if self.mode in ("first", "after", "next"):
            close = "]" if kind in ARRAY else "}"
            fixed = kind in FIELDS
            if ch == close:
                if self.mode == "next" or (fixed and self._fields(kind, row)):
                    return False
                if not self._can_close(kind, row):
                    return False
                self.stack.pop()
                self._store(row)
                return True
            if kind == "sightings" and len(row) >= len(self.timeline):
                return False
            if kind == "protect" and len(row) >= len(self.candidates):
                return False
            if kind == "compress" and (self.budget_met or len(row) >= len(self.candidates)):
                return False
            if kind in ARRAY and ARRAY[kind] is None and not self._remaining_refs(kind, row):
                return False
            if self.mode == "after":
                if ch != "," or (fixed and not self._fields(kind, row)):
                    return False
                self.mode = "next"
                return True
            if kind in ("scenes", "change_log") and self._skip():
                return False
            self.mode = "value" if kind in ARRAY else "key"
        if self.mode == "value":
            target = self.root if not kind else ARRAY.get(kind) or MAP.get(kind)
            if target is None and key in (*MAP, *ARRAY):
                target = key
            if target:
                is_list = target in ARRAY
                if ch != ("[" if is_list else "{"):
                    return False
                self.stack.append((target, [] if is_list else {}, None))
                self.mode = "first"
                return True
            if key in ("frame", "start_frame", "end_frame"):
                self.options = self._numbers(kind, row)
                self.mode, self.buf = "number", ""
                return ch in "0123456789" and self._char(ch)
        if ch != '"':
            return False
        self.options = self._strings(kind, row, key)
        self.is_key = self.mode == "key"
        self.mode, self.buf = "string", ""
        return True

    def accept(self, token):
        trial = copy(self)
        trial.stack = self.stack.copy()
        if token and all(trial._char(ch) for ch in token):
            self.__dict__.update(trial.__dict__)
            return True
        return False


class JsonGreedy:
    """Transformers logits processor for one greedy generation without beams."""

    def __init__(self, tokenizer, data, prefix, eos):
        self.parser = Prefix(data)
        if not self.parser.accept(prefix):
            raise ValueError("Unexpected structured output prefix")
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids)
        self.size = len(tokenizer)
        self.eos = eos[0] if isinstance(eos, (list, tuple)) else eos
        self.cache = {}
        self.interventions = 0

    def __call__(self, input_ids, scores):
        if len(scores) != 1:
            raise ValueError("Structured generation requires a single greedy sequence")
        if self.parser.mode in ("done", "event_loop"):
            selected = self.eos
        else:
            selected = self._choose(scores[0])
            if selected is None:
                raise ValueError("No legal continuation of the structured response")
        scores.fill_(float("-inf"))
        scores[0, selected] = 0
        return scores

    def _choose(self, scores):
        for k in (1, 64, 1024, len(scores)):
            ids = [scores.argmax().item()] if k == 1 else scores.topk(k).indices.tolist()
            for idx in ids:
                if idx in self.special or idx >= self.size:
                    continue
                if idx not in self.cache:
                    self.cache[idx] = self.tokenizer.decode([idx], clean_up_tokenization_spaces=False)
                token = self.cache[idx]
                if self.parser.accept(token):
                    return idx
            if k == 1:
                self.interventions += 1


class BatchedJsonGreedy:
    """Maintain a separate grammar and EOS state per row of a single generate call."""

    def __init__(self, tokenizer, requests, prefix, eos):
        self.rows = [JsonGreedy(tokenizer, request, prefix, eos) for request in requests]
        self.lengths = [0] * len(self.rows)
        self.finished = [False] * len(self.rows)

    def __call__(self, input_ids, scores):
        if len(scores) != len(self.rows):
            raise ValueError("Expected exactly one greedy sequence per input")
        for i, row in enumerate(self.rows):
            # generate pads early finishers. Never parse those padding tokens.
            if not self.finished[i]:
                self.lengths[i] += 1
                self.finished[i] = row.parser.mode in ("done", "event_loop")
            row(input_ids[i:i+1], scores[i:i+1])
        return scores
