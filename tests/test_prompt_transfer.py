import unittest
import torch
from src.prompt_transfer import combine


class PromptTransferTests(unittest.TestCase):
    def test_native_and_swap(self):
        s,p = torch.randn(2,3,7)
        self.assertIs(s, combine(s,p,'native'))
        self.assertIs(p, combine(s,p,'swap'))
        with self.assertRaises(ValueError):
            combine(s,p,'unknown')

    def test_mean_and_offsets(self):
        s,p = torch.randn(2,3,7)
        for mode,expected in [('center',p), ('mean',(s+p)/2)]:
            z = combine(s,p,mode)
            torch.testing.assert_close(z.mean(0),expected.mean(0))
            torch.testing.assert_close(z-z.mean(0),s-s.mean(0))
            torch.testing.assert_close(z,combine(s,p.flip(0),mode))

    def test_backward(self):
        s,p = [torch.randn(3,7,requires_grad=True) for _ in range(2)]
        combine(s,p,'center').square().sum().backward()
        self.assertGreater(s.grad.norm().item(),0.)
        self.assertGreater(p.grad.norm().item(),0.)
        torch.testing.assert_close(p.grad,p.grad[:1].expand_as(p))
        torch.testing.assert_close(s.grad.sum(0), torch.zeros(7),rtol=0,atol=2.e-6)
