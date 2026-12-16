import unittest
import torch
from src.geometry import PAIRS,shape_loss

class TestGeometry(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(len(PAIRS),32)
        q,p,tq,tp = [torch.randn(5,w,requires_grad=True) for w in (8,8,9,9)]
        b = [torch.randn(2,len(PAIRS),w) for w in (8,9)]
        zero = shape_loss((p,q,p,q),[b[0],b[0]],{})
        self.assertLess(abs(zero.item()),1.e-6)
        shape_loss((p,q,tp,tq),b,{'shared_shape': True}).backward()
        self.assertTrue(torch.isfinite(q.grad).all() and torch.isfinite(p.grad).all())
        self.assertIsNone(tq.grad)
        self.assertIsNone(tp.grad)
