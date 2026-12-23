"""Vision attention and rotary embeddings."""

import unittest
from importlib.util import find_spec




@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class VisionBatchTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("triton") and find_spec("transformers"), "requires VLM environment")
    def test_vision_rope_matches_reference_and_mixed_frames_fall_back(self):
        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
        from inference.vision_batch import FrameAttention, rotate_qk

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("needs CUDA with BF16")
        qkv = torch.randn((19, 3, 16, 72), device="cuda", dtype=torch.bfloat16)
        theta = torch.randn((19, 72), device="cuda")
        angles = (theta.cos(), theta.sin())
        q, k, v = qkv.unbind(1)
        actual = rotate_qk(qkv, *angles)
        expected = apply_rotary_pos_emb_vision(q, k, *angles)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            rotate_qk(qkv, angles[0][:-1], angles[1])

        class Original(torch.nn.Module):
            head_dim = 72

            def forward(self, hidden_states, *args, **kwargs):
                return hidden_states

        module = FrameAttention(Original()).eval()
        with torch.inference_mode():
            states = v[:18].flatten(1)
            lengths = torch.tensor([0, 8, 18], device="cuda")
            self.assertIs(module(states, lengths, tuple(t[:18] for t in angles)), states)
