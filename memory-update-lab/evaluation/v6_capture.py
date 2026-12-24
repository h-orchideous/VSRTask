"""Build question-independent V6 memory for a fixed LongVideoBench-L manifest."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

from evaluation.evaluate_lvb import log, write
from evaluation.evaluate_vsr_batch import supervise
from evaluation.longvideobench import ROOT, validation, read_sampled, subtitle_cues
from inference.inference_options import InferenceOptions
from memory import v6

DATA = ROOT / "LongVideoBench-L"
IDS = Path(__file__).with_name("lvb_l31.json")


def read(path):
    return json.loads(path.read_text())


def worker(gpu, queue, out, stop, options):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    key = "init"
    try:
        from evaluation.vsr_smoke import LocalModel

        model = LocalModel(options.model_path(), options)
        log(f"GPU {gpu} ready")
        while not stop.is_set():
            job = queue.get()
            if job is None:
                return
            key, info = job
            start = perf_counter()
            times = range(int(info["duration"]))
            sampled = []
            log(f"GPU {gpu} start {key} {len(times)}s")
            stream = read_sampled(
                DATA / "videos" / info["video_path"],
                None,
                info,
                times,
                options,
                sampled,
            )
            index = subtitle_cues(
                read(DATA / "subtitles" / info["subtitle_path"]),
                info["starting_timestamp_for_subtitles"],
                info["duration"],
                times,
            )

            def progress(update, scenes):
                log(
                    f"GPU {gpu} {key} {update['end'] + 1}/{len(times)} read {update['read_s']:.1f}s "
                    f"update {update['write_s']:.1f}s"
                )
                write(
                    out / f"{key}.partial.json", dict(last=update["end"], scenes=scenes)
                )

            memory, updates = v6.capture(model, stream, index, stop, progress)
            if len(sampled) != len(times) or updates[-1]["end"] + 1 != len(times):
                raise ValueError("Incomplete video")
            seconds = perf_counter() - start
            write(
                out / f"{key}.memory.json",
                dict(
                    video_id=key,
                    version=v6.VERSION,
                    sampled=sampled,
                    memory=memory,
                    updates=updates,
                    seconds=seconds,
                ),
            )
            (out / f"{key}.partial.json").unlink()
            log(f"GPU {gpu} frozen {key} {seconds:.1f}s")
    except InterruptedError:
        if not stop.is_set():
            raise
    except Exception as exc:
        stop.set()
        log(f"FAILED GPU {gpu} {key} {exc}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", type=Path, default=IDS)
    args = parser.parse_args()
    keys = read(args.ids)
    if not keys or len(set(keys)) != len(keys) or len(set(args.gpus)) != len(args.gpus):
        parser.error("Expected unique videos and GPUs")
    videos, _ = validation(DATA, media_ids=keys)
    opts = InferenceOptions(batch_size=2, memory_token_budget=0)
    cfg = dict(
        version=v6.VERSION,
        video_ids=keys,
        model=str(opts.model_path()),
        fps=1,
        visual=v6.VISUAL,
        window=v6.WINDOW,
        inference=opts.metadata(),
        root=str(DATA),
    )
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if (out / "run.json").exists() and read(out / "run.json") != cfg:
        raise ValueError("Cannot mix visual configurations")
    write(out / "run.json", cfg)
    ctx = mp.get_context("spawn")
    queue, stop = ctx.Queue(), ctx.Event()
    for key in sorted(keys, key=lambda k: -videos[k]["duration"]):
        if not (out / f"{key}.memory.json").exists():
            queue.put((key, videos[key]))
    for _ in args.gpus:
        queue.put(None)
    supervise(
        [
            ctx.Process(target=worker, args=(g, queue, out, stop, opts))
            for g in args.gpus
        ],
        stop,
    )
    if not all((out / f"{k}.memory.json").is_file() for k in keys):
        raise SystemExit("Missing frozen memory")
    log(f"Complete {len(keys)}/{len(keys)}")
