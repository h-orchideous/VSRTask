"""Evaluate only LongVideoBench validation at 1 fps, sharing one frozen memory per video."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from time import perf_counter, strftime
import traceback

from evaluation.evaluate_vsr_batch import supervise
from evaluation.longvideobench import (ROOT, LETTERS, QA_PROMPT, VISUAL_QA, answer, read_sampled,
                                       subtitle_cues, validation)
from evaluation.summarize_vsr import audit_batches, stage_times
from inference.inference_options import InferenceOptions
from memory.batch_memory import UPDATE_MODE
from memory.memory_pipeline import semantic_memory
from memory import layered, scene_subtitles, scene_timeline, videoledger_prompts


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def log(message):
    print(strftime("%F %T"), message, flush=True)


def evaluate(model, key, info, questions, root, out, stop):
    from evaluation.vsr_smoke import observe_video

    video = root / "videos" / info["video_path"]
    subtitles = root / "subtitles" / info["subtitle_path"] if "subtitle_path" in info else None
    times = range(int(info["duration"]))
    provenance = []
    # Keep the external transcript out of both visual generation and semantic editing.
    independent = model.prompt_version == layered.VERSION
    stream = read_sampled(video, None if independent else subtitles, info, times, model.options, provenance)
    checkpoint = out / f"{key}.partial.json"
    model.recovery_folder = out / "recovery" / key
    started = perf_counter()
    subtitle_index = None
    if independent and subtitles is not None:
        subtitle_index = subtitle_cues(json.loads(subtitles.read_text()), info["starting_timestamp_for_subtitles"],
                                       info["duration"], times)
    with (out / f"{key}.log").open("w") as handle, redirect_stdout(handle):
        memory, clips, batches = observe_video(video, model, checkpoint=checkpoint,
                                              stop=stop, clip_stream=stream, subtitle_index=subtitle_index)
    if len(provenance) != len(times) or memory.last_frame != len(times) - 1:
        raise ValueError("Incomplete sampled timeline")
    if subtitle_index is not None:
        scene_subtitles.check_transcript(memory.data, subtitle_index)
    saved = dict(video_id=key, video=str(video), metadata=info, fps=1, sampled=provenance,
                 prompt_version=model.prompt_version, uses_subtitles=subtitles is not None,
                 visual_selection=layered.SELECTION if independent else None,
                 model=str(model.options.model_path()), quantized_layers=model.quantized_layers,
                 inference=model.options.metadata(), update_mode=UPDATE_MODE,
                 memory_layout=scene_timeline.layout(model.prompt_version),
                 clips=clips, batches=batches, memory=memory.data, memory_tokens=model.count_tokens(memory.data),
                 semantic_memory_tokens=model.count_tokens(semantic_memory(memory.data)))
    audit_batches(saved, len(times))
    write(out / f"{key}.memory.json", saved)
    checkpoint.unlink()
    answers = []
    for row in questions:
        if stop.is_set():
            raise InterruptedError("Stopped before QA")
        result = answer(model, memory.data, row["question"], row["candidates"], 1,
                        instruction=VISUAL_QA if subtitles is None else None)
        reference = LETTERS[row["correct_choice"]]
        answers.append(dict(id=row["id"], question=row["question"], candidates=row["candidates"],
                            category=row["question_category"], duration_group=row["duration_group"],
                            level=row["level"], reference=reference, **result,
                            correct=result["prediction"] == reference))
    qa_s = sum(a["qa_s"] for a in answers)
    audit_answers(key, answers, questions)
    timing = stage_times(dict(saved, qa_timing=dict(setup_s=0, prepare_s=0, generate_decode_s=qa_s)))
    if timing is None:
        raise ValueError("Missing timing")
    timing["wall_s"] = perf_counter() - started
    write(out / f"{key}.qa.json", dict(video_id=key, prompt_version=model.prompt_version,
                                      answers=answers, timing=timing))
    return dict(video_id=key, status="scored", correct=sum(a["correct"] for a in answers),
                questions=len(answers), frames=len(times), updates=len(batches), timing=timing)


def worker(gpu, jobs, root, out, stop, options, counters, totals, prompt_version):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    key = f"gpu-{gpu}"
    try:
        from evaluation.vsr_smoke import LocalModel, cv2
        cv2.setNumThreads(1)
        model = LocalModel(options.model_path(), options)
        model.prompt_version = prompt_version
        log(f"GPU {gpu} ready, {model.quantized_layers} AWQ layers")
        for key, info, questions in jobs:
            if stop.is_set():
                return
            log(f"GPU {gpu} start {key} frames={int(info['duration'])}")
            result = evaluate(model, key, info, questions, root, out, stop)
            write(out / f"{key}.status.json", result)
            with counters.get_lock():
                counters[0] += 1
                counters[1] += result["questions"]
                counters[2] += result["correct"]
                done, scored, correct = counters[:]
                log(f"GPU {gpu} scored {key} {result['correct']}/{result['questions']} "
                    f"{result['timing']['total_s']:.1f}s | videos {done}/{totals[0]} "
                    f"questions {scored}/{totals[1]} correct {correct} accuracy {correct/scored:.2%}")
    except Exception as exc:
        if isinstance(exc, InterruptedError) and stop.is_set():
            return
        stop.set()
        write(out / f"{key}.status.json", dict(video_id=key, status="failed", error=str(exc),
                                               traceback=traceback.format_exc()))
        log(f"FAILED GPU {gpu} {key}: {exc}")
        raise


def audit_answers(key, answers, questions):
    """Compare the persisted label, argmax and hit with the original annotations."""
    if len(answers) != len(questions):
        raise ValueError(f"Missing answers for {key}")
    for record, row in zip(answers, questions):
        probs = record["probabilities"]
        reference = LETTERS[row["correct_choice"]]
        if (row["video_id"] != key or record["id"] != row["id"]
                or record["candidates"] != row["candidates"] or record["question"] != row["question"]
                or set(probs) != set(LETTERS[:len(row["candidates"])])
                or not all(0 <= p <= 1 for p in probs.values())
                or not math.isclose(sum(probs.values()), 1, abs_tol=1e-6)
                or record["prediction"] != max(probs, key=probs.get)
                or record["reference"] != reference
                or record["correct"] != (record["prediction"] == reference)):
            raise ValueError(f"Inconsistent answer for {row['id']}")


def resume_scored(source, out, config, videos, questions):
    """Reuse only fully scored videos. Rebuild interrupted videos from frame zero."""
    previous = json.loads((source / "run.json").read_text())
    if previous.get("prompt_version", "v2") != config.get("prompt_version", "v2"):
        raise ValueError("Cannot resume with different prompt_version")
    for field in ("dataset", "split", "smoke", "question_ids", "fps", "subtitles", "model",
                  "inference", "update_mode", "qa_prompt"):
        if previous[field] != config[field]:
            raise ValueError(f"Cannot resume with different {field}")
    if previous.get("memory_layout") != config.get("memory_layout"):
        raise ValueError("Cannot resume with different memory_layout")
    if previous.get("visual_selection") != config.get("visual_selection"):
        raise ValueError("Cannot resume with different visual_selection")
    scored, failed = set(), set()
    for path in source.glob("*.status.json"):
        status = json.loads(path.read_text())
        key = status["video_id"]
        if status["status"] == "failed":
            failed.add(key)
            continue
        if (status["status"] != "scored" or key not in videos or path.name != f"{key}.status.json"
                or (source / f"{key}.partial.json").exists()):
            raise ValueError(f"Inconsistent status in {path}")
        memory = json.loads((source / f"{key}.memory.json").read_text())
        qa = json.loads((source / f"{key}.qa.json").read_text())
        n = int(videos[key]["duration"])
        if (memory["video_id"] != key or qa["video_id"] != key or memory["metadata"] != videos[key]
                or memory.get("uses_subtitles", True) != config["subtitles"]
                or memory.get("visual_selection") != config.get("visual_selection")
                or any(doc.get("prompt_version", "v2") != config.get("prompt_version", "v2")
                       for doc in (memory, qa))
                or any(memory[k] != config[k] for k in ("model", "fps", "inference", "update_mode"))
                or memory["memory_layout"] != scene_timeline.layout(config.get("prompt_version")) or len(memory["sampled"]) != n
                or status["frames"] != n or memory["batches"][-1]["end"] != n - 1
                or status["updates"] != len(memory["batches"]) or qa["timing"] != status["timing"]
                or status["questions"] != len(qa["answers"])
                or status["correct"] != sum(a["correct"] for a in qa["answers"])):
            raise ValueError(f"Inconsistent saved video {key}")
        audit_batches(memory, n)
        if config.get("prompt_version") == layered.VERSION:
            layered.check_saved_batches(memory["batches"])
        audit_answers(key, qa["answers"], questions[key])
        scored.add(key)
    for key in scored:
        for suffix in ("memory.json", "qa.json", "log", "status.json"):
            shutil.copyfile(source / f"{key}.{suffix}", out / f"{key}.{suffix}")
    return scored, failed


def summarize(out, questions=None):
    config = json.loads((out / "run.json").read_text())
    statuses = [json.loads(path.read_text()) for path in sorted(out.glob("*.status.json"))]
    failed = [s["video_id"] for s in statuses if s["status"] == "failed"]
    done = [s for s in statuses if s["status"] == "scored"]
    rows = []
    for status in done:
        path = out / (status["video_id"] + ".qa.json")
        answers = json.loads(path.read_text())["answers"]
        if questions is not None:
            audit_answers(status["video_id"], answers, questions[status["video_id"]])
        rows.extend(answers)
    ids = {a["id"] for a in rows}
    if len(ids) != len(rows) or not ids.issubset(config["question_ids"]):
        raise ValueError("Duplicate or unexpected QA result")
    correct = sum(a["correct"] for a in rows)
    result = dict(subtitles=config.get("subtitles", True),
                  complete=not failed and len(done) == config["videos"] and len(ids) == len(config["question_ids"]),
                  videos=len(done), total_videos=config["videos"], scored=len(rows),
                  total_questions=len(config["question_ids"]), correct=correct, failed=failed,
                  accuracy=correct / len(rows) if rows else None)
    for field in ("duration_group", "category", "level"):
        total = Counter(a[field] for a in rows)
        hits = Counter(a[field] for a in rows if a["correct"])
        result[field] = {k: dict(correct=hits[k], scored=n, accuracy=hits[k]/n) for k, n in total.items()}
    if done:
        result["mean_video_s"] = {k: sum(s["timing"][k] for s in done)/len(done)
                                  for k in ("read_s", "update_s", "qa_s", "total_s", "retry_s", "wall_s")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", default=["0"])
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--smoke", action="store_true")
    select.add_argument("--video-list", type=Path, help="JSON array of unique validation video IDs")
    parser.add_argument("--prompt-version", choices=("v2", videoledger_prompts.VERSION, *scene_timeline.VERSIONS),
                        default=layered.VERSION, help="Memory prompt and format (default: v5)")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--no-subtitles", dest="subtitles", action="store_false",
                        help="Use video frames only. Do not read external subtitles or use their timing.")
    parser.add_argument("--resume-from", type=Path, help="Copy verified completed videos into a new run")
    InferenceOptions.add_arguments(parser)
    args = parser.parse_args()
    out = args.output
    if args.status:
        print(json.dumps(summarize(out), indent=2))
        return
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("Duplicate GPU")
    keys = None
    if args.video_list:
        keys = json.loads(args.video_list.read_text())
        if (not isinstance(keys, list) or not keys or any(not isinstance(k, str) for k in keys)
                or len(keys) != len(set(keys))):
            parser.error("Expected a nonempty list of distinct validation video IDs")
    try:
        videos, questions = validation(args.root, subtitles=args.subtitles, media_ids=keys)
    except ValueError as exc:
        parser.error(str(exc))
    if len(videos) != 753 or sum(map(len, questions.values())) != 1337:
        parser.error("Incomplete LongVideoBench validation manifest")
    if keys is None:
        keys = list(videos)[:3] if args.smoke else list(videos)
    ids = [q["id"] for k in keys for q in questions[k]]
    options = InferenceOptions.from_args(args)
    out.mkdir(parents=True, exist_ok=False)
    qa_prompts = {scene_timeline.VERSION: scene_timeline.QA, layered.VERSION: scene_subtitles.QA}
    config = dict(dataset=str(args.root), split="validation", smoke=args.smoke,
                  prompt_version=args.prompt_version, video_ids=keys,
                  videos=len(keys), question_ids=ids, fps=1, subtitles=args.subtitles,
                  model=str(options.model_path()), inference=options.metadata(),
                  update_mode=UPDATE_MODE, gpus=args.gpus,
                  qa_prompt=qa_prompts.get(args.prompt_version, QA_PROMPT) if args.subtitles else VISUAL_QA,
                  memory_layout=scene_timeline.layout(args.prompt_version),
                  visual_selection=layered.SELECTION if args.prompt_version == layered.VERSION else None,
                  decoder="effective_scene_edit_v2", compression="background_caption_fallback_v1")
    reused, failed = set(), set()
    if args.resume_from:
        reused, failed = resume_scored(args.resume_from, out, config, videos, questions)
        config.update(resumed_from=str(args.resume_from.resolve()), reused_videos=sorted(reused))
    write(out / "run.json", config)
    log(f"validation videos={len(keys)} questions={len(ids)} gpus={args.gpus} 1fps subtitles={args.subtitles} {options}")
    ctx = mp.get_context("spawn")
    stop, counters = ctx.Event(), ctx.Array("i", 3)
    if reused:
        baseline = summarize(out, questions)
        counters[:] = [baseline["videos"], baseline["scored"], baseline["correct"]]
        log(f"Verified {len(reused)} videos, {counters[2]}/{counters[1]} correct, "
            f"{len(keys)-len(reused)} videos remaining, retry first: {sorted(failed)}")
    # Balance long videos across devices while keeping per-video batches chronological.
    jobs = [[] for _ in args.gpus]
    loads = [0] * len(jobs)
    for k in sorted((k for k in keys if k not in reused), key=lambda k: -videos[k]["duration"]):
        i = loads.index(min(loads))
        jobs[i].append((k, videos[k], questions[k]))
        loads[i] += 128 + int(videos[k]["duration"])
    order = {k: (k not in failed, i) for i, k in enumerate(keys)}
    try:
        supervise([ctx.Process(target=worker, name=f"gpu-{gpu}",
                               args=(gpu, sorted(part, key=lambda job: order[job[0]]),
                                     args.root, out, stop, options, counters, (len(keys), len(ids)), args.prompt_version))
                   for gpu, part in zip(args.gpus, jobs) if part], stop)
    finally:
        summary = summarize(out, questions)
        write(out / "summary.json", summary)
        log(json.dumps(summary))
    if not summary["complete"]:
        raise SystemExit("Incomplete run")


if __name__ == "__main__":
    main()
