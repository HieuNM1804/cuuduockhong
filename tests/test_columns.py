import unittest
import torch
from src.columns import text_retrieval


class ColumnTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)
        self.labels = torch.tensor([0, 0, 1, 2, 2])
        self.s = [torch.randn(5, 4, requires_grad=True) for _ in range(2)]
        self.t = [torch.randn(5, 4, requires_grad=True) for _ in range(2)]

    def test_only_alternatives(self):
        loss = text_retrieval(self.s, self.t, self.labels, {})
        loss.backward()
        for x in self.s:
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0.)
            self.assertEqual(x.grad[torch.arange(5), self.labels].abs().sum().item(), 0.)
        self.assertTrue(all(x.grad is None for x in self.t))

    def test_equal_and_masked(self):
        shared = [(self.t[0]+self.t[1])*.5]*2
        self.assertEqual(text_retrieval(shared, self.t, self.labels, {}).item(), 0.)
        self.assertEqual(text_retrieval(self.s, self.s, self.labels, {'paired_columns':False}).item(), 0.)
        self.assertTrue(torch.isfinite(text_retrieval(self.s, self.t, self.labels*0, {})))

    def test_translation_invariance(self):
        offset = [z+torch.randn(1,4) for z in self.s]
        torch.testing.assert_close(text_retrieval(self.s, self.t, self.labels, {}),
                                   text_retrieval(offset, self.t, self.labels, {}))
