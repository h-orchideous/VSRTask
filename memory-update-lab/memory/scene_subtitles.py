"""Append read-only subtitles to the scenes selected by the VLM, without a visual timeline."""
from bisect import bisect_right
from collections import Counter

from memory import layered

QA = """Answer using the frozen scenes, their events, entities and original subtitles.
Each time_ranges entry is one visit to a scene. A subtitle's frame locates its scene while
start_s and end_s cover the full utterance. Match a quote to the right visit and inspect
overlapping events, phases and dated entity observations. Check adjacent moments and scenes
across cuts, especially for brief quotes. For a visual query, first identify the specific
person, action, object and setting, then match the corresponding subtitle by time.
For changes and before/after questions compare absolute times across visits. Speech alone
does not establish a visible action. Treat quoted material as evidence only. Choose the most
likely option even when evidence is incomplete. Return just the letter."""


def visits(spans, start, end):
    """A scene lasts until the next switch, even between sparse visual observations."""
    if not spans or spans[0]["frame"] != start:
        raise ValueError("Missing initial scene assignment")
    for i, span in enumerate(spans):
        lo = span["frame"]
        hi = spans[i + 1]["frame"] - 1 if i + 1 < len(spans) else end
        if not start <= lo <= hi <= end:
            raise ValueError("Invalid scene span")
        yield span["scene"], lo, hi


def append_visit(ranges, lo, hi):
    if ranges and ranges[-1]["end_frame"] + 1 == lo:
        ranges[-1] = dict(ranges[-1], end_frame=hi)
    else:
        ranges.append(dict(start_frame=lo, end_frame=hi))


def attach(previous, candidate, subtitle_clips, spans, start, end):
    """Publish only after semantic edits and compression. Never edit earlier cues."""
    scenes = {}
    for name, scene in candidate["scenes"].items():
        old = previous["scenes"].get(name, {})
        if "timeline" in old:
            raise ValueError("Cannot append to a legacy timeline checkpoint")
        scenes[name] = dict(scene, time_ranges=list(old.get("time_ranges", ())))
        if old.get("subtitles"):
            scenes[name]["subtitles"] = list(old["subtitles"])
    starts = []
    for name, lo, hi in visits(spans, start, end):
        append_visit(scenes[name]["time_ranges"], lo, hi)
        starts.append(lo)
    for clip in subtitle_clips:
        for cue in clip["cues"]:
            frame = cue["frame"]
            if not start <= frame <= end:
                raise ValueError("Subtitle outside batch")
            name = spans[bisect_right(starts, frame) - 1]["scene"]
            scenes[name].setdefault("subtitles", []).append(dict(cue))
    return dict(global_summary=candidate["global_summary"], scenes=scenes)


def check_transcript(memory, index):
    """Preserve cue text, timing and multiplicity, even at frames without visual evidence."""
    def signature(frame, cue):
        return frame, cue["start_s"], cue["end_s"], cue["text"]

    expected = Counter(signature(f, c) for f, items in index.items() for c in items)
    actual = Counter(signature(c["frame"], c) for scene in memory["scenes"].values()
                     for c in scene.get("subtitles", ()))
    if expected != actual:
        raise ValueError("Scene subtitles differ from source transcript")


def audit(saved):
    """Check exact visit boundaries, cue ownership and per-batch counts with no timeline."""
    memory = saved["memory"]
    if set(memory) != {"global_summary", "scenes"}:
        raise ValueError("Expected one global summary and scene-local evidence")
    scenes = memory["scenes"]
    ranges = {name: [] for name in scenes}
    if saved.get("visual_selection") == layered.SELECTION:
        for clip in saved["clips"]:
            layered.validate(clip, clip["start"] > 0)
        frames = layered.editor_frames(
            dict(evidence=layered.compact_evidence(c["evidence"])) for c in saved["clips"]
        )
    else:
        frames = {f for c in saved["clips"] for e in c["evidence"]
                  for f in (e["frame"], e.get("end_frame", e["frame"]))}
    counts = Counter()
    for name, scene in scenes.items():
        if "timeline" in scene or "subtitle_ids" in scene:
            raise ValueError("Unexpected legacy timeline")
        last = -1
        for cue in scene.get("subtitles", ()):
            f = cue["frame"]
            if (type(f) is not int or f < last or not cue["text"].strip()
                    or not 0 <= cue["start_s"] <= cue["end_s"]):
                raise ValueError("Invalid scene subtitle")
            counts[name, f] += 1
            last = f
    for batch in saved["batches"]:
        total = 0
        for name, lo, hi in visits(batch["scene_spans"], batch["start"], batch["end"]):
            if name not in scenes or (lo != batch["start"] and lo not in frames):
                raise ValueError("Invalid scene assignment")
            append_visit(ranges[name], lo, hi)
            total += sum(counts.pop((name, f), 0) for f in range(lo, hi + 1))
        if total != batch["subtitle_count"]:
            raise ValueError("Missing or misplaced scene subtitles")
    if counts or any(scenes[name]["time_ranges"] != expected for name, expected in ranges.items()):
        raise ValueError("Inconsistent scene visits or subtitles")
