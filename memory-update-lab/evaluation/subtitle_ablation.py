"""Compare two placements of identical subtitle cues using the same frozen V5 facts and QA prompt."""

import argparse
from pathlib import Path
import json

from evaluation.evaluate_lvb import write
from evaluation.longvideobench import LETTERS, answer
from evaluation.summarize_vsr import audit_batches
from inference.inference_options import InferenceOptions
from memory import layered, scene_subtitles, scene_timeline
from memory.memory_pipeline import model_memory, timeline_view

PROMPT = scene_timeline.LAYERED_QA.replace(
    "In each scene's timeline,", "In the supplied memory,"
).replace(
    "A cue is aligned",
    "Cues may be inline or in one global list. Match by absolute frame. A cue is aligned",
)


def normalize_cues(memory):
    """Use the same explicit frame field in both arms, even for a merged visual run."""
    view = timeline_view(memory)
    for scene in view["scenes"].values():
        if "timeline" not in scene:
            continue
        timeline = []
        for row in scene["timeline"]:
            item = row.copy()
            if "cues" not in item:
                item["cues"] = [dict(frame=item["start_frame"], **c) if "frame" not in c else c
                                for c in item.pop("subtitles", ())]
            timeline.append(item)
        scene["timeline"] = timeline
    return view


def _extract(view):
    """Move only the transcript out of a private, normalized view."""
    cues = []
    for scene in view["scenes"].values():
        cues.extend(scene.pop("subtitles", ()))
        for row in scene.get("timeline", ()):
            cues.extend(row.pop("cues"))
    return sorted(cues, key=lambda c: (c["frame"], c["start_s"]))


def separate_cues(memory):
    """Keep all speech, identities, frames, event links and visual descriptions unchanged."""
    view = normalize_cues(memory)
    view["cues"] = _extract(view)
    return view


def check_placement(original, separate):
    """Verify equivalence on the actual compact model input, including cue multiplicity."""
    before, after = model_memory(normalize_cues(original)), model_memory(separate)
    cues = _extract(before)
    if cues != after.pop("cues") or before != after:
        raise ValueError("Different evidence between subtitle layouts")
    return len(cues)


def run(source, output):
    from evaluation.vsr_smoke import LocalModel

    def read(name):
        return json.loads((source / name).read_text())

    config = read("run.json")
    if (
        config["prompt_version"] != layered.VERSION
        or not config.get("subtitles", True)
        or not read("summary.json")["complete"]
    ):
        raise ValueError("Expected a completed V5 validation run")
    options = InferenceOptions(**config["inference"])
    prompt = PROMPT
    if config["memory_layout"] == layered.LAYOUT:
        prompt = scene_subtitles.QA + "\nSubtitles appear in scenes or in the global cues list. Match using time_ranges."
    output.mkdir(exist_ok=False)
    write(
        output / "run.json",
        dict(
            source=str(source),
            prompt=prompt,
            model=config["model"],
            question_ids=config["question_ids"],
            input="frozen memory only",
        ),
    )
    model = LocalModel(Path(config["model"]), options)
    rows = []
    for key in config["video_ids"]:
        saved = read(key + ".memory.json")
        options.check_saved(saved)
        audit_batches(saved, len(saved["sampled"]))
        layered.check_saved_batches(saved["batches"])
        mem = normalize_cues(saved["memory"])
        global_cues = separate_cues(mem)
        count = check_placement(mem, global_cues)
        records = []
        for q in read(key + ".qa.json")["answers"]:
            # No labels, questions from other videos, or previous answers are added to context.
            pair = {}
            layouts = [("scene", mem), ("global", global_cues)]
            if len(rows) % 2:
                layouts.reverse()
            for label, view in layouts:
                pair[label] = answer(
                    model, view, q["question"], q["candidates"], 1, instruction=prompt
                )
            if q["reference"] not in LETTERS[: len(q["candidates"])]:
                raise ValueError("Invalid reference")
            row = dict(
                id=q["id"],
                category=q["category"],
                video_id=key,
                reference=q["reference"],
                **pair,
            )
            records.append(row)
            rows.append(row)
        write(output / (key + ".json"), dict(cues=count, answers=records))
        print(
            f"{key} checked {count} cues, scored {len(rows)}/{len(config['question_ids'])}",
            flush=True,
        )
    if [r["id"] for r in rows] != config["question_ids"]:
        raise ValueError("Incomplete or reordered comparison")
    result = dict(questions=len(rows), complete=True, answers=rows)
    for label in ("scene", "global"):
        result[label] = sum(r[label]["prediction"] == r["reference"] for r in rows)
    write(output / "summary.json", result)
    print(
        f"Correct: scene {result['scene']}, global {result['global']}, total {len(rows)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
