import unittest
import torch
from src.transport import fit_transport, transport_loss


class TransportTests(unittest.TestCase):
    def test_fixed_map(self):
        src, dst = torch.randn(30, 10), torch.randn(30, 7)
        text = torch.nn.functional.normalize(torch.randn(4,7))
        center, w, basis = fit_transport(src.requires_grad_(), dst, text)
        torch.testing.assert_close(w.T @ w, torch.eye(7), atol=2e-6, rtol=1e-5)
        contrast = (text[1:] - text[:1]).T
        torch.testing.assert_close(basis @ (basis.T @ contrast), contrast)
        self.assertFalse(any(x.requires_grad for x in (center,w,basis)))

    def test_gradients(self):
        xs, xp, ts, tp = [torch.randn(4, d,requires_grad=True) for d in (7,7,10,10)]
        fit = fit_transport(torch.randn(30,10),torch.randn(30,7),torch.randn(4,7))
        value = transport_loss((xp,xs,tp,ts),fit)
        value.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in (xp,xs)))
        self.assertIsNone(ts.grad)
        self.assertIsNone(tp.grad)

    def test_exact_alignment(self):
        source = torch.randn(30,8)
        fit = fit_transport(source,source,torch.randn(4,8))
        x = (source[:5],source[5:10])*2
        for use_residual in [True,False]:
            self.assertAlmostEqual(transport_loss(x,fit,use_residual).item(),0,places=5)
