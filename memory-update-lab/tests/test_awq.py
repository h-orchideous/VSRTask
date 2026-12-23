import unittest
from importlib.util import find_spec

from inference.inference_options import InferenceOptions


class AWQTest(unittest.TestCase):
    def test_separate_checkpoint(self):
        options = InferenceOptions(quantization="awq")
        self.assertEqual(str(options.model_path()), "/data1/ZhangHuayu/models/Qwen3.5-9B-AWQ-4bit")
        self.assertEqual(options, InferenceOptions())
        with self.assertRaisesRegex(ValueError, "incompatible"):
            options.check_saved({"inference": InferenceOptions(quantization="bf16").metadata()})

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_signed_codes_and_scale_groups(self):
        import torch
        from inference.awq_checkpoint import check_format, unpack_projection
        packed = torch.tensor([[0x76543210, -0x123457] * 4], dtype=torch.int32)
        scale = torch.tensor([[0.25, 0.5]], dtype=torch.bfloat16)
        dense, (codes, params) = unpack_projection(packed, scale, (1, 64))
        expected = [*range(-8, 0), 1, 2, 3, 4, 5, 6, 7, 7] * 2
        self.assertEqual(dense.tolist(), [[v * s for s in (.25, .5) for v in expected]])
        self.assertEqual(codes[0, :8].tolist(), [1, 35, 69, 103, 154, 188, 222, 255])
        self.assertEqual(params.tolist(), [[[.25, 0]], [[.5, 0]]])
        with self.assertRaises(ValueError):
            unpack_projection(packed, scale, (1, 128))
        with self.assertRaises(ValueError):
            check_format({"quant_method": "awq"})

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_decode_matches_prefill(self):
        import torch
        from inference.awq_checkpoint import unpack_projection
        from inference.int4_linear import Int4Linear
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("needs CUDA with BF16")
        packed = torch.randint(-(2**31), 2**31, (128, 64), dtype=torch.int32, device="cuda")
        scale = torch.rand((128, 16), dtype=torch.bfloat16, device="cuda")
        dense, data = unpack_projection(packed, scale, (128, 512))
        layer = torch.nn.Linear(512, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.weight = torch.nn.Parameter(dense, requires_grad=False)
        module = Int4Linear(layer, group_size=32, calibrated=data)
        x = torch.randn(12, 512, device="cuda", dtype=torch.bfloat16)
        reference = module(x)[:4].float()
        self.assertLess((module(x[:4]).float() - reference).norm() / reference.norm(), .012)
