import unittest
from types import SimpleNamespace
import torch
from src.ablate import shared_tokens, tie_tokens
from src.model import IndependentVisualPromptLearner


class SharingTest(unittest.TestCase):
    def setUp(self):
        self.p = IndependentVisualPromptLearner(2, 16, 7, 3)
        self.s = IndependentVisualPromptLearner(2, 16, 10, 3)
        self.model = SimpleNamespace(photo_visual_prompt=self.p, sketch_visual_prompt=self.s)

    def test_private_and_shared(self):
        pairs = shared_tokens(self.model, 2)
        self.assertEqual(len(pairs), 2)
        initial = [x.clone() for x in self.p.parameters()]
        tie_tokens(pairs, initial=True)
        self.assertTrue(torch.equal(initial[0], self.p.ctx))
        for p, q in pairs:
            torch.testing.assert_close(p, q)
        for x, z in zip(self.p.parameters(), initial):
            torch.testing.assert_close(x[1], z[1])
        self.assertEqual(shared_tokens(self.model, 0), [])
        with self.assertRaises(ValueError):
            shared_tokens(self.model, 4)

    def test_projected_update(self):
        pairs = shared_tokens(self.model, 3)
        tie_tokens(pairs, initial=True)
        expected = self.p.ctx[0].detach().clone() - .2
        opt = torch.optim.SGD([self.p.ctx, self.s.ctx], lr=.1)
        (self.p.ctx.sum()+3*self.s.ctx.sum()).backward()
        opt.step()
        tie_tokens(pairs)
        torch.testing.assert_close(self.s.ctx[0], expected)
        torch.testing.assert_close(self.p.ctx[0], expected)
