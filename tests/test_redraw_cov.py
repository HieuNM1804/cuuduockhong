import unittest
import torch
from src.redraw_cov import RedrawCovariance, leave_one_out, empirical, predicted
from torch.nn.functional import normalize

class CovTests(unittest.TestCase):
    def test_peers(self):
        g=torch.tensor([2,1,0,1,1,0,1])
        ids,m=leave_one_out(g)
        for i,x in enumerate(g):
            expected=set((g==x).nonzero().flatten().tolist())-{i}
            self.assertEqual(set(ids[i,m[i]].tolist()),expected)
            self.assertEqual(int(m[i].sum()),len(expected))

    def test_empirical(self):
        torch.manual_seed(71)
        t,p=torch.randn(3,5,8),torch.randn(9,8)
        mask=torch.arange(5)[None,:]<torch.tensor([1,3,5])[:,None]
        k=empirical(t,mask,p)
        self.assertEqual(k[0].abs().max().item(),0)
        for i in (1,2):
            z=normalize(t[i,mask[i]]) @ normalize(p).T
            torch.testing.assert_close(k[i],torch.cov((z-z.mean(1,keepdim=True)).T))
        torch.testing.assert_close(k.sum(2),torch.zeros(3,9),atol=1e-6,rtol=0)

    def test_prediction(self):
        torch.manual_seed(32)
        q,p=torch.randn(5,9),torch.randn(8,9)
        u=torch.eye(9)[:6]
        z=normalize(p)@u.T
        factors=(z-z.mean(0))[None,:,:]*(normalize(q)@u.T)[:,None,:]
        torch.testing.assert_close(predicted(q,p,u),factors@factors.mT)

    def test_gradients(self):
        torch.manual_seed(4)
        g=torch.arange(6).repeat(4)
        c=RedrawCovariance(g,torch.randn(24,17,requires_grad=True))
        frame={'text':torch.eye(13)[:8],'random':torch.eye(13)[-8:]}
        for mode in ('matched','permute','variance','random','rotate'):
            q,p,t=[torch.randn(6,d,requires_grad=True) for d in (13,13,17)]
            loss=c.loss(torch.arange(6),q,p,t,frame,dict(covariance=mode,photo_ratio=5))
            loss.backward()
            for x in (q,p):
                self.assertTrue(x.grad.isfinite().all() and x.grad.norm()>0)
            self.assertIsNone(t.grad)
            self.assertIsNone(c.features.grad)
