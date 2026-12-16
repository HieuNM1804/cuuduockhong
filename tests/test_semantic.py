import unittest

import torch

from src.semantic import semantic_loss


class TestSemantic(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(37)

        def rand(n, d):
            return torch.randn(n, d, generator=rng, requires_grad=True)

        self.x = (rand(5, 7), rand(5, 7), rand(5, 9), rand(5, 9), True,
                  rand(4, 7), rand(4, 7), rand(4, 9), rand(4, 9))
        self.y = torch.tensor([0, 2, 1, 2, 0])

    def test_gradient_boundary(self):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = semantic_loss(self.x, self.y, {})
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        for image in self.x[:2]:
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertGreater(image.grad.norm().item(), 0.)
        for i in (2, 3, 5, 6, 7, 8):
            self.assertIsNone(self.x[i].grad)

    def test_identity(self):
        p, s, _, _, _, a, b, _, _ = self.x
        x = (p, s, p, s, True, a, b, a, b)
        self.assertAlmostEqual(semantic_loss(x, self.y, {}).item(), 0.)

    def test_category_pairing(self):
        x = list(self.x)
        for i in (0, 2):
            x[i] = x[i][[4, 3, 2, 1, 0]]
        torch.testing.assert_close(semantic_loss(x, self.y, {}),
                                   semantic_loss(self.x, self.y, {}))

    def test_single_category_true_text_excluded(self):
        y = torch.zeros_like(self.y)
        x = list(self.x)
        for i in (5, 6, 7, 8):
            x[i] = x[i].clone()
            x[i][0] *= -1
        torch.testing.assert_close(semantic_loss(x, y, {}), semantic_loss(self.x, y, {}))
