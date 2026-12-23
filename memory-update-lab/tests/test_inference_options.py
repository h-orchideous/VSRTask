"""Settings, streaming order and resize behavior without a dataset or GPU."""
import argparse
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from inference.inference_options import DEFAULT_BUDGET, InferenceOptions


class InferenceOptionsTest(unittest.TestCase):
    def test_default_and_native(self):
        p = argparse.ArgumentParser()
        InferenceOptions.add_arguments(p)
        opts = InferenceOptions.from_args(p.parse_args([]))
        self.assertEqual(opts.metadata(), {"max_side": 512, "quantization": "awq", "batch_size": 4,
                                           "memory_token_budget": DEFAULT_BUDGET})
        self.assertEqual(opts.model_path().name, "Qwen3.5-9B-AWQ-4bit")
        self.assertEqual(opts.frame_size(640, 480), (512, 384))
        self.assertEqual(opts.frame_size(480, 640), (384, 512))
        self.assertEqual(opts.frame_size(1920, 1080), (512, 288))
        self.assertEqual(opts.frame_size(256, 256), (256, 256))
        self.assertEqual(opts, InferenceOptions())
        small = InferenceOptions.from_args(p.parse_args(["--max-side", "384", "--quantization", "bf16"]))
        self.assertEqual(small.frame_size(640, 480), (384, 288))
        self.assertEqual(small.quantization, "bf16")
        native = InferenceOptions.from_args(p.parse_args(["--max-side", "0", "--quantization", "bf16"]))
        self.assertEqual(native.frame_size(640, 480), (640, 480))
        self.assertEqual(native.quantization, "bf16")

    def test_compatible_snapshots_only(self):
        opts = InferenceOptions()
        opts.check_saved(dict(inference=opts.metadata()))
        for other in (None, InferenceOptions(batch_size=1).metadata(), InferenceOptions(0).metadata(),
                      InferenceOptions(quantization="bf16").metadata(), InferenceOptions(384, "bf16").metadata()):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                opts.check_saved(dict(inference=other))
        with self.assertRaises(ValueError):
            InferenceOptions(-1)
        with self.assertRaises(ValueError):
            InferenceOptions(quantization="unknown")

    @unittest.skipUnless(all(find_spec(p) for p in ("cv2", "torch", "PIL", "transformers")), "requires VLM environment")
    def test_read_one_chunk_at_a_time(self):
        import numpy as np
        from evaluation import vsr_smoke
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        with patch.object(vsr_smoke.cv2, "VideoCapture") as capture:
            cap = capture.return_value
            cap.get.return_value = 65
            cap.read.side_effect = [(True, frame)] * 65 + [(False, None)]
            clips = vsr_smoke.read_clips("synthetic.mp4")
            start, images, _ = next(clips)
            self.assertEqual((start, len(images), cap.read.call_count), (0, 64, 64))
            self.assertEqual(images[0].info["source_size"], (640, 480))
            self.assertEqual(images[0].size, (512, 384))
            self.assertEqual(images[0].getpixel((0, 0)), (255, 0, 0))
            start, images, _ = next(clips)
            self.assertEqual((start, len(images), images[0].size), (64, 1, (512, 384)))
            self.assertEqual(list(clips), [])
            cap.release.assert_called_once()
