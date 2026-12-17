import unittest
import torch
from src.shape_binding import responses,evidence,loss

class ShapeBindingTests(unittest.TestCase):
    def test_remove_main_effects(self):
        torch.manual_seed(113)
        x=torch.randn(12,15)
        u=torch.randn(8,5,15)
        a=responses(x,u,'matched')
        torch.testing.assert_close(a,responses(x,u+torch.randn(1,5,15),'matched'))
        torch.testing.assert_close(a.mean(1),torch.zeros(12,5),atol=1e-6,rtol=0)
        torch.testing.assert_close(a.mean(0),torch.zeros(8,5),atol=1e-6,rtol=0)

    def test_consistent_pair(self):
        q,p=torch.randn(2,8,10,7)
        torch.testing.assert_close(evidence(q,p),torch.einsum('ica,jca->iaj',q,p))
        torch.testing.assert_close(evidence(q.roll(1,1),p.roll(1,1)),evidence(q,p))

    def test_backward(self):
        torch.manual_seed(43)
        bank=[torch.randn(2,6,4,d) for d in (8,13)]
        for mode in ['matched','generic','whole','concept','photo','noun']:
            f=[torch.randn(5,d,requires_grad=True) for d in (8,8,13,13)]
            loss(f,bank,dict(binding=mode,photo_ratio=5)).backward()
            for y in f[:2]: self.assertTrue(y.grad.isfinite().all() and y.grad.norm()>0)
            for y in f[2:]: self.assertIsNone(y.grad)
