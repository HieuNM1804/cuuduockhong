import unittest
import torch
from src.implicit import background,evidence,loss

class HiddenTests(unittest.TestCase):
    def test_withheld(self):
        y=torch.tensor([0,2,1,0]); m=background(y,11,'hide')
        q,p=torch.randn(2,4,11)
        x=evidence(q,p,m)
        self.assertTrue((x[~m]==0).all())
        q[0,2]+=15
        p[1,0]-=15
        torch.testing.assert_close(x[0,1],evidence(q,p,m)[0,1])
        torch.testing.assert_close(x,x.transpose(0,1))

    def test_loss(self):
        for mode in ('hide','uniform','shuffle','full','placebo'):
            f=[torch.randn(n,d,requires_grad=True) for n in (8,14) for d in (11,11,18,18)]
            f.insert(4,True)
            v=loss(f,torch.arange(8),dict(implicit=mode,photo_ratio=5))
            v.backward()
            for x in f[:2]:self.assertTrue(x.grad.isfinite().all() and x.grad.norm()>0)
            for x in f[2:4]+f[5:]:self.assertIsNone(x.grad)
