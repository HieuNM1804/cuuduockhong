import unittest
import torch
from src.compat import sym_grad, reconcile, text_cost
from src.modality import divergence, modality
from src.losses import relational_kd_loss


class Compatibility(unittest.TestCase):
    def test_reference(self):
        torch.manual_seed(13)
        s,t=torch.randn(2,8,10)
        s.requires_grad_()
        loss=divergence(s,t)
        torch.testing.assert_close(torch.autograd.grad(8*loss,s)[0],sym_grad(s,t))

    def test_reconcile(self):
        torch.manual_seed(12)
        s,t,c=torch.randn(3,24,11)
        d=(sym_grad(s,t)*c).sum(-1)
        a=reconcile(s,t,c)
        after=(sym_grad(s,a)*c).sum(-1)
        torch.testing.assert_close(t[d>0],a[d>0])
        self.assertTrue((after>=-5.e-6).all())
        self.assertTrue((d<0).any())
        torch.testing.assert_close(reconcile(s,t,c*0),t)

    def test_both_branches(self):
        torch.manual_seed(42)
        q,p,tq,tp=[torch.nn.functional.normalize(torch.randn(8,d)).requires_grad_() for d in (9,9,13,13)]
        sq,sp,stq,stp=[torch.nn.functional.normalize(torch.randn(6,d)) for d in (9,9,13,13)]
        f=(p,q,tp,tq,True,sq,sp,stq,stp)
        dom=relational_kd_loss(q,p,tq,tp,.07)
        for x,grad,text,cost in zip((q,p),torch.autograd.grad(dom,(q,p)),(sq,sp),text_cost(f)):
            torch.testing.assert_close(grad @ text.T * (.07*8),cost,atol=1.e-5,rtol=1.e-5)
        value=modality(f,dict(align=1),torch.arange(8)%6)
        value.backward()
        self.assertIsNone(tq.grad)
        self.assertIsNone(tp.grad)
        self.assertTrue(torch.isfinite(q.grad).all())
