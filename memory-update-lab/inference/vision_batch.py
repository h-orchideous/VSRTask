"""Qwen3.5 BF16 vision SDPA with independent, single-frame SDPA dispatch."""

import torch
from torch import nn
import triton
import triton.language as tl
import torch.nn.functional as F


@triton.jit
def _rotate(QKV, COS, SIN, OUT, total, channels: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    # Fuse the two FP32 products, rotation and final cast without FMA rounding.
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < total
    row = i // channels
    j = i % channels
    col = j % width
    first = col < width // 2
    other = j + tl.where(first, width // 2, -(width // 2))
    pos = row * width + col
    c = tl.load(COS + pos, valid, 0.0).to(tl.float32)
    s = tl.load(SIN + pos, valid, 0.0).to(tl.float32)
    for h in tl.static_range(2):
        base = row * (3 * channels) + h * channels
        x = tl.load(QKV + base + j, valid, 0.0).to(tl.float32)
        y = tl.load(QKV + base + other, valid, 0.0).to(tl.float32)
        tl.store(OUT + h * total + i, x * c + tl.where(first, -y, y) * s, valid)


def rotate_qk(qkv, cos, sin):
    size, parts, heads, width = qkv.shape
    total = size * heads * width
    if (
        not qkv.is_cuda
        or not qkv.is_contiguous()
        or parts != 3
        or width % 2
        or not 0 < 3 * total < 2**31
        or any(t.shape != (size, width) or t.device != qkv.device for t in (cos, sin))
    ):
        raise ValueError("Incompatible visual rotary embedding shape or device")
    out = qkv.new_empty((2, size, heads, width))
    _rotate[(triton.cdiv(total, 1024),)](
        qkv,
        cos.contiguous(),
        sin.contiguous(),
        out,
        total,
        heads * width,
        width,
        1024,
        enable_fp_fusion=False,
    )
    return out.unbind(0)


class FrameAttention(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        layer = self.layer
        count = cu_seqlens.numel() - 1
        size = hidden_states.shape[0]
        # Each row must be one original attention sequence. The fallback
        # preserves the model's variable-length handling and custom masks.
        if (
            self.training
            or count < 2
            or size % count
            or position_embeddings is None
            or not hidden_states.is_cuda
            or not torch.is_inference_mode_enabled()
            or hidden_states.dtype != torch.bfloat16
            or layer.head_dim % 2
            or not 0 < hidden_states.numel() * 3 < 2**31
            or any(t.shape != (size, layer.head_dim) for t in position_embeddings)
            or kwargs.get("attention_mask") is not None
            or kwargs.get("output_attentions")
            or not torch.all(cu_seqlens.diff() == size // count)
        ):
            return layer(hidden_states, cu_seqlens, position_embeddings, max_seqlen, **kwargs)
        qkv = layer.qkv(hidden_states).reshape(size, 3, layer.num_heads, layer.head_dim)
        q, k = rotate_qk(qkv, *position_embeddings)
        v = qkv[:, 2]
        frames = [
            t.view(count, size // count, layer.num_heads, layer.head_dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        # Preserve each frame's original SDPA kernel and reduction order.
        # Batching these calls changed feature values on the measured GPU.
        attend = F.scaled_dot_product_attention
        rows = [attend(a, b, c, scale=layer.scaling) for a, b, c in zip(*(t.split(1) for t in frames))]
        result = torch.cat(rows, dim=0)
        return layer.proj(result.transpose(1, 2).reshape(size, -1))


def batch_vision_attention(model):
    for block in model.model.visual.blocks:
        if (
            type(block.attn).__name__ == "Qwen3_5VisionAttention"
            and block.attn.config._attn_implementation == "sdpa"
        ):
            block.attn = FrameAttention(block.attn).eval()
    return model
