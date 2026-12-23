"""Qwen decoder W4A16 projections using PyTorch's fused packed CUDA operator."""

import torch
from torch import nn
import torch.nn.functional as F


class Int4Linear(nn.Module):
    def __init__(self, linear, *, group_size, calibrated):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.group_size = group_size
        weight = linear.weight.detach()
        if not weight.is_cuda or weight.dtype != torch.bfloat16:
            raise ValueError("INT4 packing expects BF16 weights on CUDA")
        codes, params = calibrated
        n, k = weight.shape
        if (
            codes.dtype != torch.uint8
            or codes.shape != (n, k // 2)
            or params.dtype != torch.bfloat16
            or params.shape != (k // group_size, n, 2)
        ):
            raise ValueError("AWQ projection shape or dtype mismatch")
        codes = codes.to(weight.device).contiguous()
        params = params.to(weight.device).contiguous()
        self.register_buffer("packed", torch.ops.aten._convert_weight_to_int4pack(codes, 8))
        self.register_buffer("params", params)
        self.register_buffer("prefill_weight", weight)
        self.bias = linear.bias

    def forward(self, x):
        if x.numel() > 8 * self.in_features:
            return F.linear(x, self.prefill_weight, self.bias)
        y = torch.ops.aten._weight_int4pack_mm(
            x.reshape(-1, self.in_features).contiguous(), self.packed, self.group_size, self.params
        )
        if self.bias is not None:
            y = y + self.bias
        return y.view(*x.shape[:-1], self.out_features)
