"""Pair LongVideoBench predictions by exact question ID and verify input equivalence."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from evaluation.evaluate_lvb import audit_answers, write
from evaluation.longvideobench import validation
from evaluation.summarize_vsr import audit_batches


def read(path):
    return json.loads(path.read_text())


def sample(source, per_group, seed):
    """Select only on completion and duration, without inspecting outcomes."""
    config = read(source / "run.json")
    videos, questions = validation(Path(config["dataset"]), subtitles=config["subtitles"])
    if per_group < 1:
        raise ValueError("Expected a positive number of videos per duration group")
    available = {k for k in list(videos)[3:] if (source / f"{k}.status.json").is_file()
                 and read(source / f"{k}.status.json")["status"] == "scored"}
    rng = Random(seed)
    keys = []
    for duration in (15, 60, 600, 3600):
        pool = sorted(k for k in available if questions[k][0]["duration_group"] == duration)
        keys.extend(rng.sample(pool, per_group))
    return keys


def metrics(rows):
    n = len(rows)
    old, new = (sum(r[v] == r["reference"] for r in rows) for v in ("v2", "v3"))
    return dict(questions=n, v2_correct=old, v3_correct=new,
                v2_accuracy=old/n, v3_accuracy=new/n, delta_pp=(new-old)*100/n,
                gained=sum(r["v2"] != r["reference"] == r["v3"] for r in rows),
                lost=sum(r["v2"] == r["reference"] != r["v3"] for r in rows))


def compare(source, target):
    configs = [read(folder / "run.json") for folder in (source, target)]
    if [c.get("prompt_version", "v2") for c in configs] != ["v2", "v3"]:
        raise ValueError("Expected v2 baseline and v3 experiment")
    for key in ("dataset", "split", "fps", "subtitles", "model", "inference", "update_mode", "qa_prompt"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Unmatched {key}")
    videos, questions = validation(Path(configs[0]["dataset"]), subtitles=configs[0]["subtitles"])
    keys = configs[1]["video_ids"]
    if len(set(keys)) != len(keys) or not keys:
        raise ValueError("Expected unique videos")
    rows, timings = [], []
    for key in keys:
        pair, samples, timing = [], [], {"video_id": key}
        for version, folder in (("v2", source), ("v3", target)):
            status = read(folder / f"{key}.status.json")
            qa = read(folder / f"{key}.qa.json")
            memory = read(folder / f"{key}.memory.json")
            if (status["status"] != "scored" or any(doc["video_id"] != key for doc in (status, qa, memory))
                    or any(doc.get("prompt_version", "v2") != version for doc in (memory, qa))
                    or memory["metadata"] != videos[key] or memory["inference"] != configs[0]["inference"]
                    or memory["update_mode"] != configs[0]["update_mode"] or memory["model"] != configs[0]["model"]):
                raise ValueError(f"Invalid or incomplete {version} result for {key}")
            audit_batches(memory, int(videos[key]["duration"]))
            audit_answers(key, qa["answers"], questions[key])
            pair.append(qa["answers"])
            samples.append((memory["sampled"], memory["memory"].get("subtitles")))
            timing[version] = dict(tokens=memory["memory_tokens"], total_s=status["timing"]["total_s"],
                                   retry_s=status["timing"]["retry_s"])
        if samples[0] != samples[1] or len(samples[0][0]) != int(videos[key]["duration"]):
            raise ValueError(f"Different sampled frames or subtitles in {key}")
        timings.append(timing)
        for old, new in zip(*pair):
            rows.append(dict(id=old["id"], duration_group=old["duration_group"], category=old["category"],
                             reference=old["reference"], v2=old["prediction"], v3=new["prediction"]))
    if [row["id"] for row in rows] != configs[1]["question_ids"]:
        raise ValueError("Incomplete paired question list")
    result = dict(baseline=str(source), experiment=str(target), videos=len(keys), overall=metrics(rows),
                  by_duration={g: metrics([r for r in rows if r["duration_group"] == g])
                               for g in sorted({r["duration_group"] for r in rows})},
                  mean_per_video={v: {k: mean(t[v][k] for t in timings) for k in ("tokens","total_s","retry_s")}
                                  for v in ("v2", "v3")}, answers=rows, per_video=timings)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--select", type=Path, help="Write a new video-list JSON, excluding the smoke set")
    action.add_argument("--compare", type=Path, help="Completed v3 output directory")
    parser.add_argument("--per-group", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if args.select:
        keys = sample(args.baseline, args.per_group, args.seed)
        with args.select.open("x") as f:
            json.dump(keys, f, indent=2)
            f.write("\n")
        print(keys)
    else:
        report = compare(args.baseline, args.compare)
        write(args.compare / "paired.json", report)
        print(json.dumps({k:v for k,v in report.items() if k not in ("answers", "per_video")}, indent=2))


if __name__ == "__main__":
    main()
