import unittest
import torch
from clip.model import VisionTransformer
from src.patch_contrast import PatchContrast, contrast_prompts


class PatchContrastTests(unittest.TestCase):
    def test_antisymmetry_and_finite_gradients(self):
        torch.manual_seed(21)
        x = torch.randn(12, 3, 32, requires_grad=True)
        y = contrast_prompts(x, .15)
        torch.testing.assert_close(x[:-2], y[:-2])
        flipped = torch.cat([x[:-2], x[-2:].flip(0)])
        torch.testing.assert_close(contrast_prompts(flipped, .15)[-2:], y[-2:].flip(0))
        y[-1].square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[1:-2].abs().sum().item(), 0.)
        torch.testing.assert_close(contrast_prompts(x, 0.), x)

    @torch.no_grad()
    def test_prompt_pair_is_image_local(self):
        torch.manual_seed(55)
        visual = VisionTransformer(32, 8, 32, 3, 4, 16).eval()
        prompts = [torch.randn(2, 32) for _ in range(3)]
        images = torch.randn(5, 3, 32, 32)
        def encode(x):
            return visual(x, prompts[0], prompts[1:])
        before = encode(images)
        h = PatchContrast(visual, 2, {'depth':2, 'strength':.15})
        after = encode(images)
        self.assertGreater((before-after).abs().max().item(), .00001)
        torch.testing.assert_close(encode(images[:1]), after[:1], atol=1.e-5, rtol=1.e-4)
        h.close()
        torch.testing.assert_close(encode(images), before)
        with self.assertRaises(ValueError):
            PatchContrast(visual, 3, {'depth':1, 'strength':.15})
