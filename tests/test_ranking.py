import unittest
import torch
from src.modality import concept_ranking


class RankingTests(unittest.TestCase):
    def test_true_matches_are_excluded(self):
        labels = torch.tensor([0, 1, 1, 3, 4])
        x = torch.randn(5, 6, requires_grad=True)
        y = torch.randn(5, 6, requires_grad=True)
        value = concept_ranking([x], [y], labels, {})
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNone(y.grad)
        self.assertEqual(x.grad.gather(1,labels[:,None]).abs().sum().item(), 0)
        self.assertGreater(x.grad[:,2].abs().sum().item(), 0)

    def test_same_all_one_class(self):
        z = torch.zeros(5, dtype=torch.long)
        x = torch.randn(5, 6, requires_grad=True)
        v = concept_ranking([x], [x], z, {})
        self.assertEqual(v.item(), 0)
        v.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_invariance_to_column_offset(self):
        labs = torch.arange(5)
        x, y = torch.randn(2, 5, 6)
        a = concept_ranking([x], [y], labs, {})
        b = concept_ranking([x + torch.randn(1,6)], [y], labs, {})
        torch.testing.assert_close(a,b)
