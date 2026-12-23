"""Load cyankiwi's symmetric compressed-tensors W4A16 Qwen3.5-9B checkpoint."""
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from torch import nn

from inference.int4_linear import Int4Linear


def check_format(config):
    groups = config.get("config_groups", {})
    group = next(iter(groups.values()), {})
    weights = group.get("weights", {})
    required = dict(num_bits=4, group_size=32, symmetric=True, type="int",
                    strategy="group", actorder=None, dynamic=False)
    if (config.get("quant_method") != "compressed-tensors"
            or config.get("format") != "pack-quantized" or len(groups) != 1
            or group.get("input_activations") or group.get("output_activations")
            or any(weights.get(k) != v for k, v in required.items())):
        raise ValueError("Expected symmetric compressed-tensors W4A16, group size 32")


def unpack_projection(packed, scales, shape):
    """Keep the checkpoint codes for decode and cache the same weights for prefill."""
    n, k = shape
    if (k % 32 or packed.dtype != torch.int32 or packed.shape != (n, k // 8)
            or scales.dtype != torch.bfloat16 or scales.shape != (n, k // 32)):
        raise ValueError("Invalid packed projection or scales")
    # compressed-tensors stores the first value in the low nibble. ATen
    # expects it in the high nibble, with a fixed zero point of eight.
    raw = packed.contiguous().view(torch.uint8)
    codes = (raw << 4) | (raw >> 4)
    signed = torch.stack((raw & 15, raw >> 4), dim=-1).view(n, -1, 32).to(torch.bfloat16)
    dense = signed.sub_(8).mul_(scales.unsqueeze(-1)).view(n, k)
    params = torch.stack((scales.T, torch.zeros_like(scales.T)), dim=-1)
    return dense, (codes, params)


def empty_model(path):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    check_format(getattr(config, "quantization_config", {}))
    del config.quantization_config
    # Keep nonpersistent buffers such as RoPE frequencies initialized.
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return model


def projection_names(model, index):
    # Transformers does not execute the optional multi-token prediction head.
    keys = {name for name in index if not name.startswith("mtp.")}
    packed = {name.removesuffix("_packed") for name in keys if name.endswith(".weight_packed")}
    expected = set(dict(model.named_parameters()))
    expanded = (expected - packed) | {name + suffix for name in packed
                                     for suffix in ("_packed", "_shape", "_scale")}
    if not packed or not packed <= expected or keys != expanded:
        raise ValueError(f"AWQ index and model disagree: {sorted(keys ^ expanded)[:5]}")
    return packed


@torch.no_grad()
def load_awq(path):
    from safetensors import safe_open
    from inference.recurrent_decode import install_recurrent_graphs
    from inference.vision_batch import batch_vision_attention

    path = Path(path)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    model = empty_model(path)
    packed = projection_names(model, index)
    with ExitStack() as stack:
        files = {}
        for shard in set(index.values()):
            if Path(shard).name != shard:
                raise ValueError("Invalid checkpoint shard name")
            files[shard] = stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))

        def get(name):
            return files[index[name]].get_tensor(name)

        for name, param in list(model.named_parameters()):
            prefix, field = name.rsplit(".", 1)
            module = model.get_submodule(prefix)
            if name in packed:
                if (not isinstance(module, nn.Linear) or module.bias is not None
                        or tuple(get(name + "_shape").tolist()) != param.shape):
                    raise ValueError(f"Unexpected AWQ layer {name}")
                weight, data = unpack_projection(get(name + "_packed").cuda(),
                                                 get(name + "_scale").cuda(), param.shape)
                module.weight = nn.Parameter(weight, requires_grad=False)
                model.set_submodule(prefix, Int4Linear(module, group_size=32, calibrated=data))
            else:
                weight = get(name)
                if weight.shape != param.shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f"Unexpected BF16 tensor {name}")
                setattr(module, field, nn.Parameter(weight.cuda(), requires_grad=False))
    return install_recurrent_graphs(batch_vision_attention(model.cuda().eval())), len(packed)
