import unittest
import torch
from torch.nn.functional import normalize
from src.interactions import basis, components, scores, interaction_loss


class InteractionTests(unittest.TestCase):
    def test_nonidentifiability(self):
        # Native log odds and every cross-domain score agree. Both mixed terms flip.
        a, b = torch.eye(3)[:2]
        bases = (a[:, None], b[:, None])
        x = torch.tensor([[1., 2., 1.], [1., 2., -1.]])
        y = torch.tensor([[-2., 1., 1.], [2., -1., -1.]])
        z = x * torch.tensor([1., -1., 1.])
        w = y * torch.tensor([-1., 1., 1.])
        close = torch.testing.assert_close
        close(normalize(x) @ a, normalize(z) @ a)
        close(normalize(y) @ b, normalize(w) @ b)
        close(normalize(x) @ normalize(y).T, normalize(z) @ normalize(w).T)
        self.assertGreater(interaction_loss((w, z, y, x), (bases, bases), 'mixed').item(), 1.99)

    def test_recompose_and_invariance(self):
        torch.manual_seed(10)
        x, y, t, h = [torch.randn(n, 12) for n in (3, 7, 5, 5)]
        bases = basis(t), basis(h)
        raw = scores(x, y, bases, 'raw')
        mixed = scores(x, y, bases, 'mixed')
        diagonal = sum(scores(x, y, bases, m) for m in ('native', 'residual'))
        torch.testing.assert_close(raw[0], normalize(x) @ normalize(y).T)
        torch.testing.assert_close(diagonal[0] + mixed.sum(0), raw[0])
        new = basis(t.flip(0)), basis(h.roll(1, 0))
        torch.testing.assert_close(scores(x, y, new, 'mixed'), mixed)
        same = scores(x, y, (bases[0], bases[0]), 'mixed')
        torch.testing.assert_close(same, torch.zeros_like(same), atol=1e-6, rtol=0)

    def test_gradients_and_widths(self):
        torch.manual_seed(1)
        f = [torch.randn(5, d, requires_grad=True) for d in (8, 8, 13, 13)]
        banks = [[basis(torch.randn(4, d)) for _ in range(2)] for d in (8, 13)]
        for mode in ('mixed', 'signed', 'native', 'residual', 'raw'):
            loss = interaction_loss(f, banks, mode)
            grads = torch.autograd.grad(loss, f, allow_unused=True)
            for g in grads[:2]:
                self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
            self.assertEqual(grads[2:], (None, None))
