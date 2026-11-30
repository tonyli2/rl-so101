"""Independent TE/reset bookkeeping must match unmodified LeRobot exactly."""
import unittest
import torch
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from learning.batched_act import IndependentEnsembles


class BatchedACTTests(unittest.TestCase):
    def test_async_resets_and_subsets_match_native(self):
        generator = torch.Generator().manual_seed(81)
        native = [ACTTemporalEnsembler(.01, 100) for _ in range(4)]
        batched = IndependentEnsembles(4)
        for step in range(130):
            if step in (3, 17, 103):
                batched.reset([1]);native[1].reset()
            if step in (29, 80):
                batched.reset([0, 3]);native[0].reset();native[3].reset()
            ids = [2, 0] if step % 3 == 0 else [0, 1, 2, 3]
            chunks = torch.randn((len(ids), 100, 6), generator=generator)
            expected = torch.cat([native[index].update(chunks[i:i+1])
                                  for i, index in enumerate(ids)])
            actual = batched.update(chunks, ids)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            IndependentEnsembles(2).update(torch.zeros(2, 100, 6), [0, 0])


if __name__ == '__main__':
    unittest.main()
