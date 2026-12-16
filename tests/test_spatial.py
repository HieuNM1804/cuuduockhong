import unittest
import torch
from src.spatial import patch_loss,maps
from types import SimpleNamespace

class TestPatch(unittest.TestCase):
    def test_constant(self):
        f=SimpleNamespace(ln_post=lambda x:x,proj=torch.eye(4))
        x=torch.eye(4).unsqueeze(1).expand(-1,266,-1)
        torch.testing.assert_close(maps(f,x,16,torch.eye(4)),maps(f,x,7,torch.eye(4)))

    def test_bias(self):
        torch.manual_seed(4)
        t=(.01*torch.randn(5,49,12)).requires_grad_()
        s=(.01*torch.randn_like(t)).requires_grad_()
        y=torch.arange(5)
        for mode in ['true','all']:
            x=patch_loss(s,t,y,{'patch_mode':mode})
            z=patch_loss(s+.01*torch.randn(5,49,1),t,y,{'patch_mode':mode})
            torch.testing.assert_close(x,z)
            x.backward()
        self.assertIsNone(t.grad)
        self.assertTrue(torch.isfinite(s.grad).all())
