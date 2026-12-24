"""Structured, evidence-linked memory for a stream of video clips."""
import json
from copy import deepcopy
from math import ceil, floor


COVERAGE = ("FULLY_COVERED", "PARTIALLY_COVERED", "NOT_COVERED", "CONFLICT")


def coverage_choices(scenes):
    """Without a recorded scene there is no prior evidence to compare against."""
    return COVERAGE if scenes else ("NOT_COVERED",)


LAYOUT = "event_memory_v5"


def empty_memory():
    return dict(global_summary='', scenes={}, change_log=[])


def empty_scene():
    return dict(description="", events=[], entities={})


INPUT_FORMAT = "compact_json_ranges_v1"


def observation_runs(observations):
    """Lossless, in-order runs of the same fact within one scene-local entity."""
    i = 0
    while i < len(observations):
        first = observations[i]
        start = first["frame"]
        stop = i + 1
        while stop < len(observations):
            row = observations[stop]
            if row["frame"] != start + stop - i or row != dict(first, frame=row["frame"]):
                break
            stop += 1
        if stop == i + 1:
            yield first
        else:
            yield dict(start_frame=start, end_frame=observations[stop - 1]["frame"],
                       **{k: v for k, v in first.items() if k != "frame"})
        i = stop


def semantic_memory(memory):
    """Only the editable part goes through visual comparisons, edits and compression."""
    result = {key: value for key, value in memory.items() if key != "subtitles"}
    result["scenes"] = {name: {k: v for k, v in scene.items() if k not in ("time_ranges", "timeline", "subtitles")}
                        for name, scene in memory["scenes"].items()}
    return result


def nearby_frames(cue):
    """Both sides of a subsecond subtitle midpoint on the 1 fps grid."""
    if cue["end_s"] - cue["start_s"] >= 1:
        return ()
    mid = (cue["start_s"] + cue["end_s"]) / 2
    return (floor(mid), ceil(mid))


def inline_cues(scene):
    """Resolve scene-local subtitle IDs without giving QA two copies of the transcript."""
    if "subtitles" not in scene or "timeline" not in scene:
        return scene
    view = scene.copy()
    cues = view.pop("subtitles")
    timeline = []
    for item in scene["timeline"]:
        row = item.copy()
        row["cues"] = [cues[i] for i in row.pop("subtitle_ids")]
        timeline.append(row)
    view["timeline"] = timeline
    return view


def qa_timeline(scene, available):
    """Derive short-cue neighbours only for QA, including across a scene or batch cut."""
    rows = []
    for row in scene["timeline"]:
        if "subtitles" in row:
            cues = []
            for cue in row["subtitles"]:
                pair = sorted(available.intersection(nearby_frames(cue)))
                cues.append(dict(cue, nearby_frames=pair) if len(pair) == 2 else cue)
            row = dict(row, subtitles=cues)
        rows.append(row)
    return rows


def timeline_view(memory):
    """Project scene subtitles without modifying the saved timeline or entity records."""
    scenes = {}
    available = {f for scene in memory["scenes"].values() for row in scene.get("timeline", ())
                 for f in range(row["start_frame"], row["end_frame"] + 1)}
    for place, scene in memory["scenes"].items():
        scenes[place] = dict(inline_cues(scene))
        if any("subtitles" in row for row in scene.get("timeline", ())):
            scenes[place]["timeline"] = qa_timeline(scene, available)
    return dict(memory, scenes=scenes)


def model_memory(memory):
    """Build a read-only view. Keep the full per-frame evidence in the checkpoint."""
    view = timeline_view(memory)
    for scene in view["scenes"].values():
        scene["entities"] = {
            name: dict(entity, observations=list(observation_runs(entity["observations"])))
            for name, entity in scene["entities"].items()
        }
    return view


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def memory_text(memory):
    """Exact memory payload sent to the model, including in frozen-memory QA."""
    return compact_json(model_memory(memory)).replace("<|", "\\u003c|")


def identifier(value):
    """Keys are opaque references chosen by the VLM, never inferred from a label."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier")
    return value


def require_text(record, *keys):
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    for key in keys:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected nonempty text in {key}")


def check_interval(row, start, end):
    first, last = row.get("start_frame"), row.get("end_frame")
    if type(first) is not int or type(last) is not int or not start <= first <= last <= end:
        raise ValueError(f"Frame range must be within absolute frames {start} through {end}")


def read_phases(phases, event, prior, start):
    """An episode can have named subevents, revised in place within that episode."""
    if not isinstance(phases, dict):
        raise ValueError("phases must be an object keyed by phase name")
    result = {}
    for key, phase in phases.items():
        name = identifier(key)
        if name in result:
            raise ValueError(f"Duplicate phase {name!r}")
        require_text(phase, "summary")
        old = prior.get(name)
        if phase == old:
            continue
        check_interval(phase, event["start_frame"], event["end_frame"])
        # A continuing episode may first be split into phases after the
        # transition becomes visible. The full parent interval was checked above.
        if old and phase["start_frame"] < start and phase["start_frame"] != old["start_frame"]:
            raise ValueError("A revised phase must preserve its original start")
        result[name] = dict(start_frame=phase["start_frame"], end_frame=phase["end_frame"],
                            summary=phase["summary"].strip())
    return result


def read_scenes(scenes, start, end, previous):
    """Validate the two independent layers and resolve links within their scene."""
    if not isinstance(scenes, dict):
        raise ValueError("scenes must be an object keyed by scene name")
    result = {}
    for key, scene in scenes.items():
        name = identifier(key)
        if not isinstance(scene, dict) or not isinstance(scene.get("events", []), list):
            raise ValueError(f"Scene {key!r} needs an events array")
        unexpected = set(scene) - {"description", "events", "entities"}
        if unexpected:
            raise ValueError(f"Unexpected fields in scene {key!r}: {sorted(unexpected)}")
        description = scene.get("description", "")
        if not isinstance(description, str):
            raise ValueError("Use a string for the scene description")
        if name in result:
            raise ValueError(f"Duplicate scene name {key!r}")
        target = empty_scene()
        target["description"] = description.strip()
        by_id = {}
        prior_events = {e["id"]: e for e in previous.get(name, {}).get("events", [])}
        for event in scene.get("events", []):
            require_text(event, "id", "event")
            ref = event["id"]
            prior = prior_events.get(ref)
            if "entities" in event or "observations" in event:
                raise ValueError("Place entities alongside events in the scene")
            if event == prior:
                continue
            original_start = prior is not None and event.get("start_frame") == prior["start_frame"]
            check_interval(event, prior["start_frame"] if original_start else start, end)
            if event["end_frame"] < start:
                raise ValueError("Frame range for a revision must include current evidence")
            if ref in by_id:
                raise ValueError(f"Duplicate event ID {ref!r} in scene {name!r}")
            entry = dict(id=ref, start_frame=event["start_frame"], end_frame=event["end_frame"],
                         event=event["event"].strip())
            entry["phases"] = read_phases(event.get("phases", {}), event, prior["phases"] if prior else {}, start)
            target["events"].append(entry)
            by_id[ref] = entry
        old = previous.get(name, {})
        target["entities"] = read_entities(scene.get("entities", {}), name, by_id,
                                           start, end, old.get("entities", {}))
        if not target["events"] and not target["entities"]:
            if name not in previous:
                raise ValueError("A new scene needs a dated event or entity observation")
            if not target["description"] or target["description"] == old["description"]:
                continue
        result[name] = target
    return result


def expand_observations(observations, history, start, end):
    """Recognize exact input echoes. Only expand explicit in-clip intervals."""
    runs = None
    for row in observations:
        require_text(row, "relation", "reference")
        if "start_frame" not in row and "end_frame" not in row:
            yield row
            continue
        if "frame" in row:
            raise ValueError("An observation cannot have both frame and an interval")
        if runs is None:
            runs = list(observation_runs(history))
        if row in runs:
            continue
        check_interval(row, start, end)
        fields = {k: v for k, v in row.items() if k not in ("start_frame", "end_frame")}
        for frame in range(row["start_frame"], row["end_frame"] + 1):
            yield dict(frame=frame, **fields)


def read_entities(entities, scene, by_id, start, end, previous):
    """An observation can stand alone or explicitly reference a sibling event."""
    if not isinstance(entities, dict):
        raise ValueError("entities must be an object keyed by entity ID")
    result = {}
    for key, entity in entities.items():
        name = identifier(key)
        if not isinstance(entity, dict) or not isinstance(entity.get("observations"), list):
            raise ValueError(f"Entity {key!r} needs an observations array")
        description = entity.get("description", "")
        if not isinstance(description, str) or (description.strip() and not entity["observations"]):
            raise ValueError("An entity description needs text and a dated observation")
        target = dict(description=description.strip(), observations=[])
        old = previous.get(name, {})
        for field in ("entity", "instance_id"):
            if field in entity:
                require_text(entity, field)
                target[field] = entity[field]
        for obs in expand_observations(entity["observations"], old.get("observations", []), start, end):
            if "scene" in obs and obs["scene"] != scene:
                raise ValueError(f"Scene mismatch for {key!r} in {scene!r}")
            if obs in old.get("observations", []):
                continue
            frame = obs.get("frame")
            if type(frame) is not int or not start <= frame <= end:
                raise ValueError(f"Observation frame must be within {start} through {end}")
            row = dict(frame=frame, relation=obs["relation"], reference=obs["reference"])
            if "event_id" in obs:
                ref = identifier(obs["event_id"])
                if ref not in by_id:
                    raise ValueError(f"Unknown event_id {ref!r} for {key!r} in {scene!r}")
                event = by_id[ref]
                if not event["start_frame"] <= frame <= event["end_frame"]:
                    raise ValueError(f"Observation frame outside event {ref!r}")
                row["event_id"] = ref
            if "aspect" in obs:
                require_text(obs, "aspect")
                row["aspect"] = obs["aspect"]
            target["observations"].append(row)
        if target["observations"]:
            result[name] = target
        elif any(target.get(k) and target[k] != old.get(k)
                 for k in ("description", "entity", "instance_id")):
            raise ValueError("A revised description needs a current dated observation")
    return result


def checked_clip_decision(result, start, end, previous):
    """Validate a clip-sized delta in the same layout as the stored memory."""
    if not isinstance(result, dict) or result.get("coverage") not in COVERAGE:
        raise ValueError("Supply a valid clip coverage label")
    require_text(result, "reason")
    if "entities" in result:
        raise ValueError("Place entities inside each scene, alongside events")
    raw_scenes = result.get("scenes", {})
    if "events" in result:
        raise ValueError("Place events inside each scene, alongside entities")
    # An exact echo of an entire stored record is already applied, including
    # all its evidence. No text similarity or alias handling is involved.
    if isinstance(raw_scenes, dict):
        raw_scenes = {k: v for k, v in raw_scenes.items()
                      if k not in previous["scenes"] or v != previous["scenes"][k]}
    delta = empty_memory()
    summary = result.get("global_summary", "")
    if not isinstance(summary, str):
        raise ValueError("global_summary must be text")
    delta["global_summary"] = summary.strip()
    delta["scenes"] = read_scenes(raw_scenes, start, end, previous["scenes"])
    changes = result.get("change_log", [])
    if not isinstance(changes, list):
        raise ValueError("change_log must be an array")
    for item in changes:
        require_text(item, "change")
        if item in previous["change_log"]:
            continue
        if type(item.get("frame")) is not int or not start <= item["frame"] <= end:
            raise ValueError("Change frame outside clip")
        delta["change_log"].append(deepcopy(item))
    # An exact prior ID revises its event. Every other declared ID is local,
    # regardless of how it is spelled. Observation references must resolve above.
    owners = {e["id"]: key for key, scene in previous["scenes"].items() for e in scene["events"]}
    for key, scene in delta["scenes"].items():
        for event in scene["events"]:
            ref = event["id"]
            if ref in owners and owners[ref] != key:
                raise ValueError(f"Event {ref!r} belongs to another scene")
    label = result["coverage"]
    if label not in coverage_choices(previous["scenes"]):
        raise ValueError("Empty memory requires NOT_COVERED for initialization")
    if label in ("FULLY_COVERED", "CONFLICT"):
        if delta["scenes"] or result.get("change_log"):
            raise ValueError("FULLY_COVERED and CONFLICT cannot modify memory")
        if delta["global_summary"]:
            # The explicit no-write label takes precedence over descriptive text.
            delta["summary_ignored_on_skip"] = True
            delta["global_summary"] = ""
    elif not delta["scenes"] and not ((delta["global_summary"] or delta["change_log"]) and previous["scenes"]):
        raise ValueError("Describe the missing evidence and include a dated event or entity observation for the update")
    return dict(delta, coverage=label, reason=result["reason"])


class Memory:
    """One video memory. Each scene owns its events and entity histories."""

    def __init__(self):
        self.data = empty_memory()
        self.last_frame = -1
        self.last_event = None

    def update(self, decision, start, end):
        if start <= self.last_frame or end < start:
            raise ValueError("Clip ranges must be chronological and disjoint")
        delta = checked_clip_decision(decision, start, end, self.data)
        if not delta["scenes"] and not delta["global_summary"] and not delta["change_log"]:
            self.last_frame = end
            return []

        data = deepcopy(self.data)
        if delta["global_summary"]:
            data["global_summary"] = delta["global_summary"]
        existing = {e["id"]: e for scene in data["scenes"].values() for e in scene["events"]}
        for key, scene_edit in delta["scenes"].items():
            scene = data["scenes"].setdefault(key, empty_scene())
            if scene_edit["description"]:
                scene["description"] = scene_edit["description"]
        previous_event = self.last_event
        ids = {}
        events = [(key, event) for key, scene in delta["scenes"].items() for event in scene["events"]]
        for index, (key, event) in enumerate(sorted(events, key=lambda item: item[1]["start_frame"])):
            scene = data["scenes"][key]
            prior_event = existing.get(event["id"])
            event_id = prior_event["id"] if prior_event is not None else f"{start}:{index}"
            ids[key, event["id"]] = event_id
            previous_event = dict(scene=key, event_id=event_id, end_frame=event["end_frame"])
            if prior_event is None:
                scene["events"].append(dict(event, id=event_id))
            else:
                # Keep the initial time and every old evidence link. The model
                # supplies a complete revision of the narrative for this event.
                prior_event.update(event=event["event"], end_frame=event["end_frame"])
                for phase_name, phase in event["phases"].items():
                    old = prior_event["phases"].get(phase_name)
                    first = old["start_frame"] if old else phase["start_frame"]
                    prior_event["phases"][phase_name] = dict(phase, start_frame=first)

        for key, scene_edit in delta["scenes"].items():
            entities = data["scenes"][key]["entities"]
            for name, item in scene_edit["entities"].items():
                entity = entities.setdefault(name, dict(description="", observations=[]))
                for field in ("description", "entity", "instance_id"):
                    if item.get(field):
                        entity[field] = item[field]
                for obs in sorted(item["observations"], key=lambda row: row["frame"]):
                    if "event_id" in obs:
                        obs = dict(obs, event_id=ids[key, obs["event_id"]])
                    entity["observations"].append(obs)
        if delta["change_log"]:
            data["change_log"].extend(sorted(delta["change_log"], key=lambda row: row["frame"]))
        self.data = data
        self.last_event = previous_event
        self.last_frame = end
        return list(ids.values())
