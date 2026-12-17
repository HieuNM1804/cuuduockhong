import unittest
import torch
from src.order_switch import events, discrepancy, switch_loss

class OrderTests(unittest.TestCase):
    def test_events(self):
        a=torch.tensor([[4.,3.,2.]])
        b=torch.tensor([[3.,4.,1.]])
        x=events(a,b,True)
        torch.testing.assert_close(x, torch.tensor([[0.,1.,0.,-1.,0.,0.,0.,0.,0.]]))
        torch.testing.assert_close(x,-events(b,a,True))
        torch.testing.assert_close(events(a,a+2,True),torch.zeros_like(x))
        torch.testing.assert_close(events(a,0*b,True),.5*events(a,0*b,True).sign())
        y=events(a.roll(1,1),b.roll(1,1),True)
        self.assertLess(abs(discrepancy(x,y,'count').item()),1e-5)
        self.assertGreater(discrepancy(x,y,'signed').item(),.9)

    def test_gradients(self):
        torch.manual_seed(9)
        for mode in ('signed','count','shuffle','unsigned','smooth'):
            x=[torch.randn(7,11,requires_grad=True) for _ in range(6)]
            cfg=dict(order_switch=mode,redraw_rank='roll',redraw_branch='split',photo_ratio=5.)
            loss=switch_loss(*x,{'text':torch.eye(11)},cfg)
            loss.backward()
            for p in x[:3]:self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)
            for p in x[3:]:self.assertIsNone(p.grad)
