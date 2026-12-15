"""Mixed decode batches should only run topk over the requested span."""

import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.logprob_processor import get_top_logprobs  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMixedTopLogprobs(CustomTestCase):
    def test_decode(self):
        logprobs = torch.arange(60, dtype=torch.float32).reshape(6, 10).neg()
        logprobs = torch.stack([row.roll(i) for i, row in enumerate(logprobs)])
        spans = []

        class RecordTopk(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.topk.default:
                    spans.append(args[0].shape[0])
                return func(*args, **(kwargs or {}))

        for nums, rows in (
            ([0, 0, 3, 0, 1, 0], 3),
            ([0, 0, 2, 0, 0, 0], 1),
            ([0, 0, 3, 1, 2, 4], 4),
            ([3, 1, 0, 0, 0, 0], 2),
            ([1, 0, 0, 0, 0, 2], 6),
            ([2] * 6, 6),
            ([0] * 6, 6),
        ):
            for keep_tensors in (True, False):
                with self.subTest(nums=nums, keep_tensors=keep_tensors):
                    spans.clear()
                    with RecordTopk():
                        values, ids = get_top_logprobs(
                            logprobs, nums, no_copy_to_cpu=keep_tensors
                        )
                    self.assertEqual(spans, [rows])
                    self.assertEqual(len(values), len(nums))
                    self.assertEqual(len(ids), len(nums))
                    for i, k in enumerate(nums):
                        expected, indices = logprobs[i].topk(k)
                        if keep_tensors:
                            torch.testing.assert_close(values[i], expected)
                            torch.testing.assert_close(ids[i], indices)
                        else:
                            self.assertEqual(values[i], expected.tolist())
                            self.assertEqual(ids[i], indices.tolist())


if __name__ == "__main__":
    unittest.main()
