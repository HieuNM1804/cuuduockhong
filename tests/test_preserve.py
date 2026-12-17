import unittest
import torch
from src.preserve import residual, targets, Preserve


class FrozenTests(unittest.TestCase):
    def test_leave_one_out(self):
        x = torch.eye(5,requires_grad=True)
        t,valid = targets(x,torch.tensor([0,0,1,1,2]),torch.zeros(5,dtype=torch.long))
        self.assertFalse(t['same'].requires_grad)
        self.assertEqual(valid.tolist(),[True,True,True,True,False])
        torch.testing.assert_close(t['same'][:4],x[[1,0,3,2]])
        self.assertEqual(t['different'][:2,:2].sum().item(),0.)
        self.assertEqual(t['different'][2:4,2:].sum().item(),0.)

    def test_contrast_invariance(self):
        u = torch.eye(5)[:,:2]
        x = torch.randn(8,5)
        a = residual(x,u)
        torch.testing.assert_close(a@u,torch.zeros(8,2))
        torch.testing.assert_close(a,residual(x+torch.randn(8,2)@u.T,u))

    def test_branch_and_mask(self):
        f = Preserve.__new__(Preserve)
        f.u = f.v = torch.eye(6)[:,:2]
        f.table = {'same':torch.randn(5,6)}
        f.photo = torch.randn(5,6)
        f.valid = torch.tensor([True,False,True,True,True])
        p,q = [torch.randn(2,6,requires_grad=True) for _ in range(2)]
        f.loss((p,q),torch.tensor([[2,1],[4,0]]),'same').backward()
        self.assertTrue(p.grad.norm()>0 and q.grad.norm()>0)
        self.assertEqual(q.grad[1].norm().item(),0.)
        torch.testing.assert_close(q.grad[:,:2],torch.zeros(2,2),atol=2e-6,rtol=0)
