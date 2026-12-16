import unittest
import torch
from clip.model import VisionTransformer
from src.output_prompts import OutputPrompts, configure


class OutputPromptTest(unittest.TestCase):
    def test_unit_norm_and_gradients(self):
        torch.manual_seed(24)
        head = OutputPrompts(16, 8, .3)
        x = torch.randn(6, 16, requires_grad=True)
        y = head(x)
        torch.testing.assert_close(y.norm(dim=1), torch.ones(6))
        torch.testing.assert_close(head(x[:1]), y[:1], atol=1.e-5, rtol=1.e-4)
        y[:, 0].sum().backward()
        for t in (head.keys, x):
            self.assertTrue(torch.isfinite(t.grad).all() and t.grad.norm() > 0)

    @torch.no_grad()
    def test_checkpoint_and_removal(self):
        torch.manual_seed(26)
        v = VisionTransformer(32, 8, 32, 3, 4, 16).eval()
        config = {'count':16, 'strength':.3}
        x = torch.randn(4, 3, 32, 32)
        original = v(x)
        head, handle = configure(v, config)
        head.keys.normal_()
        expected = v(x)
        handle.remove()
        torch.testing.assert_close(v(x), original)
        _, restored = configure(v, config, head.state_dict())
        torch.testing.assert_close(v(x), expected)
        restored.remove()
