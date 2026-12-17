import unittest
import torch
from src.duel import align, swap, choices

class DuelTests(unittest.TestCase):
    def test_swap(self):
        x=torch.randn(9,5,9,dtype=torch.double)
        pairs=swap(x)
        torch.testing.assert_close(pairs, pairs.transpose(0,2))
        torch.testing.assert_close(pairs, swap(x+torch.randn(9,5,1,dtype=x.dtype)+torch.randn(1,5,9,dtype=x.dtype)))
        torch.testing.assert_close(pairs[0,:,1],x[0,:,0]+x[1,:,1]-x[0,:,1]-x[1,:,0])

    def test_pairs_and_gradient(self):
        q=torch.tensor([0,0,1,1,2,2])
        f=[torch.randn(6,7) for _ in range(4)]
        for mode in ['hard','uniform','scramble','easy','all','single']:
            m=choices(f,q,mode,3)
            self.assertFalse(m[q[:,None]==q[None,:]].any())
            self.assertTrue((m.sum(1)==(4 if mode=='all' else 3)).all())
            a,b=[torch.randn(6,3,6,requires_grad=True) for _ in range(2)]
            align(a,b,m,mode).backward()
            self.assertTrue(a.grad.isfinite().all() and a.grad.norm()>0)
            self.assertIsNone(b.grad)
