import unittest
import torch
from torch.nn.functional import normalize
from src.response import moment,center,response_loss

class ResponseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.z,self.t,self.p=torch.randn(8,9),torch.randn(5,9),torch.randn(4,9)
        self.g=torch.arange(4).repeat_interleave(2)
        self.c=self.g//2

    def test_explicit_cross_moment(self):
        v=normalize(self.z)
        d=v-v[torch.arange(8)^1]
        y=center(normalize(self.p))@d.T
        x=d@center(normalize(self.t)).T
        t=moment(self.z,self.t,self.g,self.c,'paired')
        torch.testing.assert_close(center(normalize(self.p))@t.T,y@x/8)
        torch.testing.assert_close(t, moment(torch.cat((self.z,torch.randn(1,9))),self.t,
            torch.cat((self.g,torch.tensor([4]))),torch.cat((self.c,torch.tensor([2]))),'paired'))

    def test_gradients(self):
        p=torch.randn(4,7,requires_grad=True)
        t=torch.randn(5,7,requires_grad=True)
        for mode in ['paired','different','shuffle','identity','shrink']:
            r=moment(self.z,self.t,self.g,self.c,mode)
            loss=response_loss(p,t,self.p.requires_grad_(),r.requires_grad_())
            grad=torch.autograd.grad(loss,(p,t,self.p,r),allow_unused=True)
            self.assertTrue(torch.isfinite(grad[0]).all() and grad[0].norm()>0)
            self.assertEqual(grad[1:],(None,None,None))
