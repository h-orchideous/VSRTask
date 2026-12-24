"""Paired diagnostics for the fixed retained validation set. Runs after prediction."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from evaluation.v6_capture import read, IDS, DATA
from evaluation.v6_qa import check_memory, digest
from evaluation.evaluate_lvb import audit_answers
from evaluation.longvideobench import validation


def report(root, source, runs):
    keys = read(IDS)
    videos, questions = validation(DATA, media_ids=[])
    totals = Counter()
    entries = []
    for key in keys:
        doc = read(source / f"{key}.memory.json")
        scenes = check_memory(doc, key, videos[key])["scenes"]
        facts = [r["fact"] for r in scenes.values()]
        totals.update(
            dict(
                videos=1,
                frames=len(doc["sampled"]),
                seconds=doc["seconds"],
                windows=len(scenes),
                cues=sum(len(r["subtitles"]) for r in scenes.values()),
                adjacent_equal=sum(a == b for a, b in zip(facts, facts[1:])),
                at_limit=sum(r["at_limit"] for r in scenes.values()),
            )
        )
        per_video = []
        for run in runs:
            cfg = read(root / run / "run.json")
            if read(Path(cfg["source"]) / "run.json")["video_ids"] != keys:
                raise ValueError("Wrong manifest")
            path = Path(cfg["source"]) / f"{key}.memory.json"
            if digest(path) != read(root / run / f"{key}.predictions.json")["sha256"]:
                raise ValueError("Prediction source changed")
            answers = read(root / run / f"{key}.qa.json")["answers"]
            audit_answers(key, answers, questions[key])
            per_video.append(answers)
        for group in zip(*per_video, strict=True):
            first = group[0]
            row = dict(
                id=first["id"], category=first["category"], reference=first["reference"]
            )
            for run, a in zip(runs, group):
                row.update(
                    {
                        run: a["prediction"],
                        run + "_method": a["method"],
                        run + "_tokens": a["input_tokens"],
                        run + "_seconds": round(a["qa_s"], 3),
                    }
                )
            entries.append(row)
    with (root / "paired.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(entries)
    print("Capture", dict(totals))
    for run in runs:
        hits = [r for r in entries if r["reference"] == r[run]]
        gains = [r for r in hits if r[runs[0]] != r["reference"]]
        losses = [r for r in entries if r[run] != r["reference"] == r[runs[0]]]
        print(
            run,
            len(hits),
            "/",
            len(entries),
            "gained",
            len(gains),
            "lost",
            len(losses),
            "input",
            sum(r[run + "_tokens"] for r in entries),
            "qa_s",
            round(sum(r[run + "_seconds"] for r in entries), 1),
        )
        print(
            {
                k: (
                    sum(
                        r[run] == r["reference"] for r in entries if r["category"] == k
                    ),
                    v,
                )
                for k, v in Counter(r["category"] for r in entries).items()
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("results/lvb_l_v6"))
    args = parser.parse_args()
    report(args.root, args.root / "frozen", args.runs)
