"""Replay fixed-shape Qwen3.5 recurrent blocks only during greedy single-token decode."""

import torch
from torch import nn


class RecurrentDecode(nn.Module):
    """A graph belongs to one layer and exactly one pair of in-place cache tensors."""

    def __init__(self, block, stream, first):
        super().__init__()
        self.block = block
        self.index = block.linear_attn.layer_idx
        self.stream = stream
        self.first = first
        self.replays = 0
        self.clear()

    def clear(self):
        self.graph = self.static_x = self.static_y = None
        self.conv = self.state = None
        self.warmups = 0

    def forward(self, hidden_states, **kwargs):
        x = hidden_states
        cache = kwargs.get("past_key_values")
        # Qwen's recurrent blocks use neither RoPE nor position_ids. Attention
        # blocks with a growing KV history always run through Transformers.
        if (
            x.ndim != 3
            or x.shape[1] != 1
            or x.shape[0] > 8
            or cache is None
            or not torch.is_inference_mode_enabled()
            or kwargs.get("attention_mask") is not None
            or kwargs.get("cu_seq_lens_q") is not None
            or self.training
        ):
            self.clear()
            return self.block(x, **kwargs)
        layer = cache.layers[self.index]
        if getattr(layer, "record_past", True) or not cache.has_previous_state(self.index, state_idx=0):
            self.clear()
            return self.block(x, **kwargs)
        conv, state = layer.conv_states[0], layer.recurrent_states[0]
        if conv is not self.conv or state is not self.state:
            self.clear()
            self.conv, self.state = conv, state
        if self.warmups < 2:
            self.warmups += 1
            return self.block(x, **kwargs)
        if self.graph is None:
            # A pool token cannot be reused after the previous generation
            # has released all its graphs. Create one per cache lifetime.
            if self.first or not hasattr(cache, "_vsr_graph_pool"):
                cache._vsr_graph_pool = torch.cuda.graph_pool_handle()
            self.static_x = x.clone()
            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                graph.capture_begin(pool=cache._vsr_graph_pool)
                try:
                    self.static_y = self.block(self.static_x, **kwargs)
                finally:
                    graph.capture_end()
            current.wait_stream(self.stream)
            self.graph = graph
        else:
            self.static_x.copy_(x)
        self.graph.replay()
        self.replays += 1
        return self.static_y


def install_recurrent_graphs(model):
    layers = model.model.language_model.layers
    stream = torch.cuda.Stream(device=model.device)
    # One sequential worker per GPU. These blocks always run in capture
    # order, never concurrently, and can share temporary allocations.
    first = True
    for index, layer in enumerate(layers):
        if type(layer).__name__ == "Qwen3_5DecoderLayer" and layer.block_type == "linear_attention":
            layers[index] = RecurrentDecode(layer, stream, first).eval()
            first = False
    return model
