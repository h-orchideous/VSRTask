"""Verify exclusive phase boundaries and no counting of old or failed clips."""
import unittest
from importlib.util import find_spec

from profiling.generation_timing import GenerationTimer, phase_summary


@unittest.skipUnless(find_spec("torch"), "requires torch")
class GenerationTimerTest(unittest.TestCase):
    def setUp(self):
        from torch import nn

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.visual = nn.Identity()

            def forward(self, x, images=False):
                return self.model.visual(x) if images else x

        self.model = FakeModel()

    def test_first_forward_only_and_nested_vision(self):
        timer = GenerationTimer(self.model, True, iter([0, 1, 2, 5, 9, 19]).__next__)
        with timer.measure():
            self.model(0, images=True)
            self.model(1)
            self.model(2)
        t = timer.timings(20)
        self.assertEqual(t, dict(generate_setup_s=1, vision_encode_s=3, prefill_s=5, token_decode_s=10,
                                 text_decode_s=1, generate_decode_s=20))
        self.assertEqual(self.model(3, images=True), 3)

    def test_preencoded_vision_is_not_subtracted_from_prefill(self):
        timer = GenerationTimer(self.model, True, iter([0, 1, 4, 6, 8, 19]).__next__)
        with timer.measure():
            self.model.model.visual(0)
            self.model(0)
            self.model(1)
        t = timer.timings(20)
        self.assertEqual(t, dict(generate_setup_s=3, vision_encode_s=3, prefill_s=2, token_decode_s=11,
                                 text_decode_s=1, generate_decode_s=20))

    def test_text_has_no_vision_time(self):
        timer = GenerationTimer(self.model, False, iter([0, 1, 3, 7]).__next__)
        with timer.measure():
            self.model(1)
        t = timer.timings(7)
        self.assertEqual((t["vision_encode_s"], t["prefill_s"], t["token_decode_s"]), (0, 2, 4))

    def test_failure_removes_all_hooks(self):
        timer = GenerationTimer(self.model, True, lambda: 0)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with timer.measure():
                raise RuntimeError("failed")
        self.model(0, images=True)
        self.assertIsNone(timer.visual_start)
        self.assertIsNone(timer.first_logits)

    def test_missing_vision_is_not_counted_as_zero(self):
        timer = GenerationTimer(self.model, True, lambda: 0)
        with timer.measure():
            self.model(1)
        with self.assertRaisesRegex(RuntimeError, "vision"):
            timer.timings(1)


class PhaseSummaryTest(unittest.TestCase):
    def test_weighted_decode_rate_and_incomplete_measurements(self):
        a = dict(generate_setup_s=1, vision_encode_s=2, prefill_s=3, token_decode_s=4,
                 text_decode_s=0, generate_decode_s=10, generated_tokens=8, json_guard_s=0.1)
        b = dict(a, token_decode_s=10, generate_decode_s=16, generated_tokens=34)
        rows = [a, b, {"generate_decode_s": 111}, dict(a, recovered_after_validation=True)]
        result = phase_summary(rows)
        self.assertEqual(result["measured"], 2)
        self.assertEqual(result["decode_tokens_per_s"], 3)
        self.assertEqual(result["mean"]["json_guard_s"], 0.1)
        self.assertEqual(result["share_of_generation"]["token_decode_s"], 14 / 26)
        self.assertEqual(phase_summary([{}]), {"measured": 0})
        self.assertNotIn("peak_allocated_gib", result)
        peaks = phase_summary([dict(a, peak_allocated_gib=33, peak_reserved_gib=37),
                               dict(b, peak_allocated_gib=32, peak_reserved_gib=38)])
        self.assertEqual(peaks["peak_allocated_gib"], 33)
        self.assertEqual(peaks["peak_reserved_gib"], 38)
        self.assertNotIn("peak_allocated_gib", peaks["totals"])
