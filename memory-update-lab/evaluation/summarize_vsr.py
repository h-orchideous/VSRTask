"""Audit an official VSR 10-minute batch and summarize only completed QA."""
import argparse
import json
from statistics import mean, median
from pathlib import Path

from profiling.generation_timing import phase_summary
from memory.batch_memory import UPDATE_MODE, validate_gradients
from memory.memory_pipeline import LAYOUT
from memory import scene_timeline


def read(path):
    return json.loads(path.read_text())


def stage_times(qa):
    """Only include fully measured samples. Missing measurements are never zero."""
    clips = qa.get("clips", [])
    keys = ("setup_s", "prepare_s", "generate_decode_s")
    batches = qa.get("batches")
    writes = clips if batches is None else batches
    calls = clips if batches is None else [call for b in batches for call in
             (b["evaluator"], b["optimizer"], *(b.get("compression") or {}).get("calls", []))]
    if (not calls or not all(k in qa.get("qa_timing", {}) for k in keys)
            or any("decode_s" not in c or c.get("recovered_after_validation") for c in clips)
            or any("memory_s" not in row for row in writes)
            or any(any(k not in call for k in (*keys, "validation_s", "retry_s")) for call in calls)):
        return None
    read_s = sum(c["decode_s"] for c in clips)
    write_s = sum(row["memory_s"] for row in writes)
    update_s = sum(c[k] for c in calls for k in keys) + write_s
    qa_s = sum(qa["qa_timing"][k] for k in keys)
    return dict(read_s=read_s, update_s=update_s, qa_s=qa_s, total_s=read_s + update_s + qa_s,
                generation_s=sum(c["generate_decode_s"] for c in calls), local_write_s=write_s,
                validation_s=sum(c["validation_s"] for c in calls),
                retry_s=sum(c["retry_s"] for c in calls) + qa["qa_timing"].get("retry_s", 0.0))


def audit_batches(saved, total_frames):
    size = saved["inference"]["batch_size"]
    rows = saved["clips"]
    subtitles = None
    if saved.get("uses_subtitles") is False and (
            "subtitles" in saved["memory"] or any(b.get("subtitle_count") for b in saved["batches"])):
        raise ValueError("External subtitles in a video-only evaluation")
    if saved.get("prompt_version") in scene_timeline.VERSIONS:
        scene_timeline.audit(saved)
    elif saved.get("update_mode") == UPDATE_MODE and "sampled" in saved and saved.get("uses_subtitles", True):
        subtitles = saved["memory"].get("subtitles", [])
        if [(c["start_frame"], c["end_frame"]) for c in subtitles] != [(r["start"], r["end"]) for r in rows]:
            raise ValueError("Subtitle clips do not match the sampled timeline")
    cursor = 0
    for batch in saved["batches"]:
        expected = 1 if cursor == 0 and saved.get("update_mode") == UPDATE_MODE else size
        group = rows[cursor:cursor + expected]
        if subtitles is not None:
            count = sum(len(s["cues"]) for s in subtitles[cursor:cursor + expected])
            if count != batch["subtitle_count"]:
                raise ValueError("Subtitle count differs from committed batch")
        budget = saved["inference"].get("memory_token_budget")
        if budget:
            compression = batch.get("compression") or {}
            if (compression.get("budget") != budget or compression.get("after_tokens", budget+1) > budget
                    or (compression["before_tokens"] > budget) != bool(compression["calls"])
                    or (compression["before_tokens"] > budget) != bool(compression["scenes"])):
                raise ValueError("Inconsistent batch memory token budget")
        if (not group or batch["size"] != len(group) or batch["start"] != group[0]["start"]
                or batch["end"] != group[-1]["end"] or batch["outcome"] not in ("committed", "skipped")
                or (len(group) < expected and batch["end"] != total_frames - 1)
                or batch["evaluator"]["batch_size"] != len(group)
                or batch["optimizer"]["batch_size"] != 1 or batch["optimizer"]["vision_encode_s"] != 0):
            raise ValueError("Inconsistent visual batch or optimizer call")
        initial = cursor == 0 and saved.get("update_mode") in (UPDATE_MODE, "batched_vlgrad_v2")
        validate_gradients(group, batch["start"], scenes={} if initial else None)
        if initial and batch["coverage"] != "NOT_COVERED":
            raise ValueError("First batch must initialize empty memory with NOT_COVERED")
        cursor += len(group)
    if cursor != len(rows):
        raise ValueError("Uncommitted clips included in completed batches")
    if saved["inference"].get("memory_token_budget") and "memory_tokens" in saved:
        if saved.get("semantic_memory_tokens", saved["memory_tokens"]) != saved["batches"][-1]["compression"]["after_tokens"]:
            raise ValueError("Final memory token count differs from last commit")


def timing_summary(samples):
    complete = [record["timing"] for record in samples if "timing" in record]
    if not complete:
        return dict(measured=0)
    return dict(measured=len(complete), **{
        name: {k: fn(row[k] for row in complete) for k in complete[0]}
        for name, fn in (("mean", mean), ("median", median))})


def summarize(folder, videos, *, running=False):
    samples = []
    visual_calls, optimizer_calls, compression_calls, qa_calls = [], [], [], []
    scored = correct = failures = frames = clips = repaired = recovered = retries = audited = 0
    for video, count in videos:
        sample = video.stem
        entry = dict(sample=sample, status="pending", expected_frames=count)
        samples.append(entry)
        status_path = folder / f"{sample}.status.json"
        memory_path = folder / f"{sample}.memory.json"
        partial_path = folder / f"{sample}.partial.json"
        if status_path.exists():
            status = read(status_path)
            if status["sample"] != sample or status["status"] not in ("failed", "scored"):
                raise ValueError(f"Invalid status for {sample}")
            if status["status"] == "failed":
                failures += 1
                entry.update(status="failed", stage=status["stage"], details=status_path.name)
            else:
                qa = read(folder / f"{sample}.qa.json")
                saved = read(memory_path)
                if (not saved["committed"] or saved["sample"] != sample or partial_path.exists()
                        or "prediction" in saved or any(qa.get(k) != v for k, v in saved.items())
                        or qa["prediction"]["answer"] != status["prediction"]
                        or qa["reference"] != status["reference"] or qa["correct"] != status["correct"]
                        or status["correct"] != (status["prediction"] == status["reference"])):
                    raise ValueError(f"Inconsistent QA or memory for {sample}")
                scored += 1
                correct += int(status["correct"])
                entry.update(status)
                qa_calls.append(qa.get("qa_timing", {}))
                timing = stage_times(qa)
                if timing is not None:
                    entry["timing"] = timing
        if entry["status"] != "scored":
            if partial_path.exists():
                saved = read(partial_path)
            elif memory_path.exists():
                saved = read(memory_path)
            else:
                continue
            if entry["status"] != "failed":
                entry["status"] = "partial" if partial_path.exists() else "awaiting_qa"
        if saved["memory_layout"] != LAYOUT or Path(saved["video"]).resolve() != video.resolve():
            raise ValueError(f"Incompatible checkpoint for {sample}")
        cursor = 0
        records = saved["clips"]
        batched = saved.get("update_mode") in (UPDATE_MODE, "batched_vlgrad_v2", "batched_vlgrad_v1")
        calls = records
        if batched:
            audit_batches(saved, count)
            calls = [b["evaluator"] for b in saved["batches"]]
            edits = [b["optimizer"] for b in saved["batches"]]
            optimizer_calls.extend(edits)
            compression = [call for b in saved["batches"] for call in (b.get("compression") or {}).get("calls", [])]
            compression_calls.extend(compression)
            entry["compression_calls"] = len(compression)
            entry.update(batches_completed=len(edits), optimizer_generation=phase_summary(edits),
                         pending_clips=len((saved.get("pending_batch") or {}).get("clips", [])))
        visual_calls.extend(calls)
        entry["memory_generation"] = phase_summary(calls)
        for rec in records:
            expected = min(64, count - cursor)
            if (expected <= 0 or rec["start"] != cursor or rec["end"] != cursor + expected - 1
                    or rec["images"] != expected or (not batched and rec["outcome"] not in ("committed", "skipped"))):
                raise ValueError(f"Frame coverage error in {sample} at {cursor}")
            cursor += expected
        if entry["status"] == "scored" and cursor != count:
            raise ValueError(f"Incomplete video scored for {sample}")
        if saved.get("last_frame", cursor - 1) != cursor - 1:
            raise ValueError(f"Inconsistent checkpoint cursor in {sample}")
        scenes = saved["memory"]["scenes"]
        if "entities" in saved["memory"]:
            raise ValueError(f"Unexpected global entities in {sample}")
        entry.update(frames_completed=cursor, clips_completed=len(records), scenes=len(scenes),
                     events=sum(len(s["events"]) for s in scenes.values()),
                     entities=sum(len(s["entities"]) for s in scenes.values()),
                     json_repairs=sum(bool(c.get("json_repair")) for c in records),
                     recovered=sum(bool(c.get("recovered_after_validation")) for c in records),
                     audited=sum(bool(c.get("validation_repair")) for c in records),
                     retries=sum(len(c.get("failed_attempts", [])) for c in (calls + edits + compression if batched else calls)))
        frames += cursor
        clips += len(records)
        repaired += entry["json_repairs"]
        recovered += entry["recovered"]
        retries += entry["retries"]
        audited += entry["audited"]
    state = "complete" if scored == len(videos) else "running" if running else "stopped"
    if failures and running:
        state = "paused"
    return dict(dataset="VSI-SUPER-Recall", split="test_10mins", memory_layout=LAYOUT,
                status=state, total=len(videos), scored=scored, failed=failures, correct=correct,
                accuracy=correct / scored if state == "complete" else None,
                expected_frames=sum(n for _, n in videos), frames_completed=frames,
                expected_clips=sum((n + 63) // 64 for _, n in videos), clips_completed=clips,
                json_repairs=repaired, recovered=recovered, audited=audited, retries=retries,
                memory_generation=phase_summary(visual_calls), optimizer_generation=phase_summary(optimizer_calls),
                compression_generation=phase_summary(compression_calls),
                batches_completed=len(optimizer_calls), qa_generation=phase_summary(qa_calls),
                timing=timing_summary(samples), samples=samples)


if __name__ == "__main__":
    import cv2
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/data1/ZhangHuayu/datasets/VSI-SUPER-Recall"))
    parser.add_argument("--running", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Only audit official videos 0, 1, 2")
    args = parser.parse_args()
    paths = pq.read_table(args.root / "test_10mins.parquet", columns=["video_path"])["video_path"].to_pylist()
    if len(paths) != 60 or len({Path(v).stem for v in paths}) != 60:
        parser.error("Expected 60 distinct official samples")
    if args.smoke:
        ids = {f"{i:08d}" for i in range(3)}
        paths = [v for v in paths if Path(v).stem in ids]
        if len(paths) != 3:
            parser.error("Missing smoke videos")
    videos = []
    for path in sorted(paths):
        video = args.root / path
        cap = cv2.VideoCapture(str(video))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if count <= 0:
            raise ValueError(f"Cannot read frame count for {video}")
        videos.append((video, count))
    result = summarize(args.folder, videos, running=args.running)
    result["scope"] = "smoke_012" if args.smoke else "full"
    tmp = args.folder / "run_summary.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(args.folder / "run_summary.json")
    print({k: v for k, v in result.items() if k != "samples"})
