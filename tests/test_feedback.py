import unittest
import torch
from clip.model import VisionTransformer
from src.feedback import Feedback


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(62)
        self.m = VisionTransformer(32, 8, 32, 12, 4, 16).eval()
        self.tokens = [torch.randn(3, 32, requires_grad=True) for _ in range(12)]

    def forward(self, x):
        return self.m(x, self.tokens[0], self.tokens[1:])

    @torch.no_grad()
    def test_inference(self):
        x = torch.randn(5, 3, 32, 32)
        baseline = self.forward(x)
        h = Feedback(self.m, 3, .15, True)
        y = self.forward(x)
        self.assertIsNone(h.direction)
        self.assertFalse(h.readouts)
        self.assertTrue((y - baseline).abs().max() > 1.e-5)
        torch.testing.assert_close(y[:1], self.forward(x[:1]), atol=1.e-5, rtol=1.e-4)
        h.close()
        torch.testing.assert_close(self.forward(x), baseline)

    def test_teacher_only_trains_prefix(self):
        h = Feedback(self.m, 3, .15, True)
        p, q = [self.forward(torch.randn(4, 3, 32, 32)) for _ in range(2)]
        t = [torch.randn(4, 20, requires_grad=True) for _ in range(2)]
        anchors = [torch.randn(5, k) for k in [16, 16, 20, 20]]
        loss = h.loss((p, q, *t, True, *anchors), torch.arange(4), {'adaptive':False})
        self.assertFalse(h.readouts)
        loss.backward()
        for x in self.tokens[:8]:
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm() > 0)
        self.assertTrue(all(x.grad is None for x in self.tokens[8:] + t))
        h.close()
