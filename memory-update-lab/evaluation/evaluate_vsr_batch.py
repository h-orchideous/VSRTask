"""Evaluate official 10-minute VSR videos, stopping all workers on the first failed sample."""
import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout, redirect_stderr
import traceback
import time

from inference.inference_options import InferenceOptions
from memory.batch_memory import UPDATE_MODE


def reuse_scored_sample(video, source, out, layout, model_path, qa_prompt, options=None):
    """Resume an interrupted batch without rerunning QA on a finished sample."""
    sample = video.stem
    files = [source / f"{sample}.{suffix}" for suffix in ("memory.json", "qa.json", "status.json", "log")]
    if not all(p.is_file() for p in files) or (source / f"{sample}.partial.json").exists():
        return False
    memory, qa, status = (json.loads(p.read_text()) for p in files[:3])
    if status.get("status") != "scored" or qa.get("qa_prompt") != qa_prompt:
        return False
    if options is not None:
        options.check_saved(memory)
        if qa.get("qa_inference") != options.metadata():
            raise ValueError(f"Incompatible QA inference settings in {sample}")
    if (memory.get("memory_layout") != layout or memory.get("model") != str(model_path)
            or memory.get("sample") != sample or status.get("sample") != sample
            or Path(memory["video"]).resolve() != video.resolve()
            or "prediction" in memory or not memory.get("committed")
            or any(qa.get(k) != v for k, v in memory.items())
            or status["prediction"] != qa["prediction"]["answer"]
            or status["reference"] != qa["reference"]
            or status["correct"] != qa["correct"]
            or qa["correct"] != (status["prediction"] == status["reference"])):
        raise ValueError(f"Inconsistent scored sample {sample}")
    if source.resolve() == out.resolve():
        return True
    for path in files:
        shutil.copyfile(path, out / path.name)
    (out / files[2].name).write_text(json.dumps(dict(status, reused_from=str(source)), indent=2))
    return True


class RecoveryGate:
    """Respect a manual pause marker at batch boundaries."""

    def __init__(self, out, stop):
        self.folder = out
        self.stop = stop

    def is_set(self):
        while not self.stop.is_set():
            if not any(self.folder.glob("*.paused")):
                return False
            time.sleep(2)
        return True


def worker(gpu, videos, root, out, stop, resume_from=None, repair=False, options=InferenceOptions()):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from evaluation import vsr_smoke

    model = None
    gate = RecoveryGate(out, stop) if repair else stop
    for video in videos:
        if gate.is_set():
            return
        sample = video.stem
        memory = out / f"{sample}.memory.json"
        qa = out / f"{sample}.qa.json"
        model_path = options.model_path()
        if resume_from and reuse_scored_sample(video, resume_from, out, vsr_smoke.LAYOUT, model_path,
                                               vsr_smoke.VSR_QA_PROMPT, options):
            continue
        stage = "memory"
        with (out / f"{sample}.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                args = SimpleNamespace(root=root, sample=sample, video=video, ask_memory=None,
                                       score_memory=None, output=memory, checkpoint=out / f"{sample}.partial.json",
                                       model=model_path, stop=gate)
                if resume_from:
                    snapshot = args.checkpoint
                    if not snapshot.exists():
                        snapshot = resume_from / f"{sample}.partial.json"
                    if not snapshot.exists():
                        snapshot = resume_from / f"{sample}.memory.json"
                    if snapshot.exists():
                        args.resume_snapshot = snapshot
                args.model_load_s = 0.0
                if model is None:
                    load_start = time.perf_counter()
                    model = vsr_smoke.LocalModel(args.model, options)
                    vsr_smoke.torch.cuda.synchronize()
                    args.model_load_s = time.perf_counter() - load_start
                if repair:
                    model.recovery_folder = out / "recovery" / sample
                if not (args.output.exists() and not args.checkpoint.exists() and resume_from == out):
                    vsr_smoke.run(args, model=model)
                if stop.is_set():
                    return
                stage = "qa"
                args.output, args.score_memory = qa, memory
                vsr_smoke.run(args, model=model)
                report = json.loads(qa.read_text())
                status = dict(sample=sample, status="scored", correct=report["correct"],
                              prediction=report["prediction"]["answer"], reference=report["reference"])
            except InterruptedError:
                if stop.is_set():
                    return
                raise
            except Exception as exc:
                stop.set()
                traceback.print_exc(file=log)
                status = dict(sample=sample, status="failed", stage=stage, error=str(exc), update_mode=vsr_smoke.UPDATE_MODE,
                              inference=options.metadata())
                status_path = out / f"{sample}.status.json"
                status_path.write_text(json.dumps(status, indent=2))
                raise
            (out / f"{sample}.status.json").write_text(json.dumps(status, indent=2))


def supervise(workers, stop):
    pending = {}
    try:
        for proc in workers:
            proc.start()
            pending[proc.sentinel] = proc
        while pending:
            for sentinel in wait(list(pending)):
                proc = pending.pop(sentinel)
                proc.join()
                if proc.exitcode:
                    # Give other workers time to save their pending batch.
                    if stop.is_set():
                        for other in pending.values():
                            other.join(timeout=180)
                    raise SystemExit(f"{proc.name} exited with code {proc.exitcode}; inspect sample logs")
    finally:
        for proc in pending.values():
            if proc.is_alive():
                proc.terminate()
        for proc in pending.values():
            proc.join()


if __name__ == "__main__":
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data1/ZhangHuayu/datasets/VSI-SUPER-Recall"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--resume-from", type=Path, help="Previous run directory with compatible clip snapshots")
    parser.add_argument("--gpus", nargs="+", default=["0"])
    parser.add_argument("--smoke", action="store_true", help="Evaluate official samples 0, 1 and 2")
    parser.add_argument("--repair-failures", action="store_true", help="Retry only the failed stage, saving invalid outputs")
    InferenceOptions.add_arguments(parser)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_side < 0:
        parser.error("--max-side must be nonnegative")
    options = InferenceOptions.from_args(args)
    paths = pq.read_table(args.root / "test_10mins.parquet", columns=["video_path"])["video_path"].to_pylist()
    videos = sorted(args.root / path for path in paths)
    if len(videos) != 60 or len({v.stem for v in videos}) != 60 or not all(v.is_file() for v in videos):
        parser.error("Expected 60 distinct videos in the official test manifest")
    if args.smoke:
        selected = {f"{i:08d}" for i in range(3)}
        videos = [v for v in videos if v.stem in selected]
        if len(videos) != 3:
            parser.error("Missing an official smoke sample")
    if args.resume_from and not args.resume_from.is_dir():
        parser.error("Missing resume directory")
    if args.resume_from:
        # Check every snapshot before opening a log for writing or launching any worker.
        for video in videos:
            for suffix in ("memory", "partial", "qa"):
                source = args.resume_from / f"{video.stem}.{suffix}.json"
                if not source.is_file():
                    continue
                saved = json.loads(source.read_text())
                if (saved.get("update_mode") != UPDATE_MODE or saved.get("inference") != options.metadata()
                        or suffix == "qa" and saved.get("qa_inference") != options.metadata()):
                    parser.error(f"Cannot mix inference settings in {source}. Start a fresh run.")
    resume_in_place = args.resume_from and args.resume_from.resolve() == args.output.resolve()
    if resume_in_place:
        for path in args.output.glob("*.status.json"):
            if json.loads(path.read_text())["status"] != "scored":
                parser.error(f"Check and recover {path.name} before continuing in place")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    supervise([ctx.Process(target=worker, name=f"gpu-{gpu}",
                           args=(gpu, videos[i::len(args.gpus)], args.root, args.output, stop, args.resume_from, args.repair_failures, options))
               for i, gpu in enumerate(args.gpus)], stop)
