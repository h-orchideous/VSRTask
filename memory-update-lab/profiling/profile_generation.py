"""Time a short sequence of real, full memory updates, without QA or scoring."""
import argparse
import json
from contextlib import closing
from itertools import islice
from pathlib import Path

from PIL import Image

from inference.inference_options import InferenceOptions
from memory.memory_feedback import CLIP_FRAMES
from memory.batch_memory import UPDATE_MODE, clip_groups, evaluate_group, commit_group
from memory.memory_pipeline import Memory
from evaluation.vsr_smoke import LocalModel, read_clips
import torch


def warm_up(model, size):
    # Exercise the vision path and cached decode without inspecting the test video.
    images = [Image.new("RGB", size, "gray")] * CLIP_FRAMES
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": "Describe the color."}]
    prompt = model.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
    batch = model.processor(text=[prompt], images=images, return_tensors="pt").to(model.model.device)
    with torch.inference_mode():
        model.model.generate(**batch, min_new_tokens=4, max_new_tokens=4, do_sample=False)
    torch.cuda.synchronize()


def profile(args):
    options = InferenceOptions.from_args(args)
    args.model = args.model or options.model_path()
    model = LocalModel(args.model, options, profile_guard=True)
    factor = model.processor.image_processor.patch_size * model.processor.image_processor.merge_size
    size = options.frame_size(640, 480)
    warm_up(model, tuple(x + (-x % factor) for x in size))
    memory = Memory()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(video=str(args.video), model=str(args.model), gpu=torch.cuda.get_device_name(),
                  inference=options.metadata(), quantized_layers=model.quantized_layers,
                  warmup="synthetic 64 frames, 4 tokens", update_mode=UPDATE_MODE, clips=[], batches=[])
    with closing(read_clips(args.video, options)) as stream:
        for group in clip_groups(islice(stream, args.clips), options.batch_size):
            pending = evaluate_group(model, memory, group)
            batch = commit_group(model, memory, pending)
            report["clips"].extend(pending["clips"])
            report["batches"].append(batch)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
            print(json.dumps(batch, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=4)
    InferenceOptions.add_arguments(parser)
    args = parser.parse_args()
    if args.clips < 1 or not args.video.is_file() or args.output.exists():
        parser.error("Expected an existing video, positive clip count and a new output file")
    profile(args)
