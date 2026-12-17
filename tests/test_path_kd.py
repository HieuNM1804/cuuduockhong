import unittest
import torch
from torch.nn.functional import normalize
from src.path_kd import route, language_branch


class PathTests(unittest.TestCase):
    def test_linearized_effect(self):
        torch.manual_seed(12)
        s, p, t, u = [normalize(torch.randn(7, d).double()) for d in (32,32,48,48)]
        d = s @ p.T - t @ u.T
        d -= d.mean(1, keepdim=True)
        for sign in (1., -1.):
            gs, gp = sign * d @ p, sign * d.T @ s
            for mode in ('free','line','forward'):
                a,b = route(s,p,t,u,gs,gp,mode)
                for x, g in ((s,a),(p,b)):
                    self.assertLess((x*g).sum(1).abs().max(), 1e-7)
                change = a @ p.T + s @ b.T
                coef = (change*d).sum(1) / d.square().sum(1)
                self.assertLess((change - coef[:,None]*d).abs().max(), 5e-5)
                if mode == 'free':
                    self.assertLess(change.abs().max(), 5e-5)
                elif mode == 'forward':
                    self.assertGreater(coef.min(), -1e-4)
                    if sign > 0: self.assertGreater(coef.mean(), .01)

    def test_duplicate_anchors_and_teacher(self):
        torch.manual_seed(5)
        f = [torch.randn(4,d).repeat(2,1).requires_grad_() for d in (16,16,24,24)]
        p,s,_,_ = language_branch(f, {'path_kd':'forward'})
        (p[:,0]-s[:,1]).sum().backward()
        for x in f[:2]:self.assertTrue(torch.isfinite(x.grad).all())
        for x in f[2:]:self.assertIsNone(x.grad)
