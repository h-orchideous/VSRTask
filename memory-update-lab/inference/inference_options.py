"""Shared video and weight settings for local inference and batch workers."""
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_BUDGET = 2964
MODELS = Path("/data1/ZhangHuayu/models")
MODES = ("awq", "bf16")


@dataclass(frozen=True)
class InferenceOptions:
    max_side: int = 512
    quantization: str = "awq"
    batch_size: int = 4
    memory_token_budget: int = DEFAULT_BUDGET

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if type(self.memory_token_budget) is not int or self.memory_token_budget < 0:
            raise ValueError("memory_token_budget must be a nonnegative integer")
        if self.max_side < 0:
            raise ValueError("max_side must be nonnegative (0 keeps the source size)")
        if self.quantization not in MODES:
            raise ValueError(f"Expected one of {MODES}")

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument("--memory-token-budget", type=int, default=cls.memory_token_budget,
                            help="Maximum tokens in committed memory, 0 disables compression (default %(default)s)")
        parser.add_argument("--batch-size", type=int, default=cls.batch_size,
                            help="Consecutive clips in one visual batch and one memory update (default %(default)s)")
        parser.add_argument("--max-side", type=int, default=cls.max_side,
                            help="Maximum decoded frame side before grid padding, 0 for native (default %(default)s)")
        parser.add_argument("--quantization", choices=MODES, default=cls.quantization,
                            help="Qwen3.5-9B precision (default %(default)s)")

    @classmethod
    def from_args(cls, args):
        return cls(args.max_side, args.quantization, args.batch_size, args.memory_token_budget)

    def model_path(self):
        return MODELS / ("Qwen3.5-9B-AWQ-4bit" if self.quantization == "awq" else "Qwen3.5-9B")

    def frame_size(self, width, height):
        longest = max(width, height)
        if not self.max_side or longest <= self.max_side:
            return width, height
        scale = self.max_side / longest
        return max(1, round(width * scale)), max(1, round(height * scale))

    def metadata(self):
        fields = asdict(self)
        if not self.memory_token_budget:
            fields.pop("memory_token_budget")
        return fields

    def check_saved(self, saved):
        if saved.get("inference") != self.metadata():
            raise ValueError("Missing or incompatible inference settings. Start a fresh output directory.")
