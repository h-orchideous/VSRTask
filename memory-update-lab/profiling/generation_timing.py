"""Single-device timing boundaries for Qwen's unchunked greedy generation."""
from contextlib import ExitStack, contextmanager
from time import perf_counter


PHASES = ("vision_encode_s", "prefill_s", "token_decode_s")


class GenerationTimer:
    """Use synchronized wall time at stage boundaries, never on each decode step."""

    def __init__(self, model, with_images, clock=None):
        self.model = model
        self.with_images = with_images
        self.clock = clock or self._synced_time
        self.visual_start = self.visual_end = None
        self.forward_start = self.first_logits = None

    def _synced_time(self):
        import torch
        torch.cuda.synchronize(self.model.device)
        return perf_counter()

    def _before_vision(self, module, args):
        if self.visual_start is not None:
            raise RuntimeError("Unexpected repeated visual encoding in single-clip generation")
        self.visual_start = self.clock()

    def _after_vision(self, module, args, output):
        self.visual_end = self.clock()

    def _before_forward(self, module, args):
        self.forward_start = self.clock()
        self.before.remove()

    def _after_forward(self, module, args, output):
        self.first_logits = self.clock()
        self.after.remove()

    @contextmanager
    def measure(self):
        with ExitStack() as cleanup:
            self.before = self.model.register_forward_pre_hook(self._before_forward)
            cleanup.callback(self.before.remove)
            self.after = self.model.register_forward_hook(self._after_forward)
            cleanup.callback(self.after.remove)
            if self.with_images:
                vision = self.model.model.visual
                cleanup.callback(vision.register_forward_pre_hook(self._before_vision).remove)
                cleanup.callback(vision.register_forward_hook(self._after_vision).remove)
            self.start = self.clock()
            yield
            self.end = self.clock()

    def timings(self, text_end):
        if self.first_logits is None or self.forward_start is None:
            raise RuntimeError("Missing initial model forward for generation timing")
        vision = 0.0
        setup = self.forward_start - self.start
        prefill = self.first_logits - self.forward_start
        if self.with_images:
            if (self.visual_start is None or self.visual_end is None or
                    not self.start <= self.visual_start <= self.visual_end <= self.first_logits):
                raise RuntimeError("Expected one vision pass before the first logits")
            vision = self.visual_end - self.visual_start
            # Transformers can pre-encode images while preparing generation,
            # or the first forward can encode them internally.
            if self.visual_end <= self.forward_start:
                setup -= vision
            elif self.visual_start >= self.forward_start:
                prefill -= vision
            else:
                raise RuntimeError("Vision pass straddles initial model forward")
        return dict(generate_decode_s=text_end - self.start,
                    generate_setup_s=setup,
                    vision_encode_s=vision,
                    prefill_s=prefill,
                    token_decode_s=self.end - self.first_logits,
                    text_decode_s=text_end - self.end)


class TimedProcessor:
    """Optional diagnostic only. CUDA events exclude waiting for preceding model kernels."""

    def __init__(self, processor):
        self.processor = processor
        self.events = []

    def __call__(self, input_ids, scores):
        import torch
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = self.processor(input_ids, scores)
        end.record()
        self.events.append((start, end))
        return result

    def elapsed_s(self):
        # The end of generate has already been synchronized.
        return sum(a.elapsed_time(b) for a, b in self.events) / 1000


def phase_summary(records):
    """Time-weighted shares, only for complete measurements of successful calls."""
    fields = (*PHASES, "generate_setup_s", "text_decode_s", "generate_decode_s", "generated_tokens")
    rows = [r for r in records if not r.get("recovered_after_validation") and all(k in r for k in fields)]
    if not rows:
        return {"measured": 0}
    if all("json_guard_s" in r for r in rows):
        fields += ("json_guard_s",)
    totals = {k: sum(r[k] for r in rows) for k in fields}
    total = totals["generate_decode_s"]
    decode = totals["token_decode_s"]
    # Per-call peaks must not be summed across batches or devices.
    peaks = {key: max(row[key] for row in rows) for key in ("peak_allocated_gib", "peak_reserved_gib")
             if all(key in row for row in rows)}
    return dict(measured=len(rows), totals=totals, **peaks,
                mean={k: v / len(rows) for k, v in totals.items()},
                share_of_generation={k: totals[k] / total for k in PHASES} if total else {},
                decode_tokens_per_s=totals["generated_tokens"] / decode if decode else None)
