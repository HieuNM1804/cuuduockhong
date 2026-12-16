import unittest
import torch
from src.coverage import coverage, depth_target, precision_weight


class RetrievalCoverageTests(unittest.TestCase):
    def test_seen_precision(self):
        bank = (torch.tensor([[1.,0.], [.7,.7], [0.,1.], [-1.,0.]]), torch.tensor([0,0,1,1]))
        v = coverage(torch.eye(2), torch.arange(2), bank, 2)
        torch.testing.assert_close(v,torch.tensor([1.,.5]))
        with self.assertRaises(ValueError):
            coverage(torch.eye(2),torch.arange(2),bank,7)

    def test_mass_preserves_other_odds(self):
        y = torch.tensor([0,0])
        z = torch.tensor([[1.,2.,-1.],[-2.,1.,1.]],requires_grad=True)
        p = torch.tensor([1.,0.])
        t = depth_target(z,y,p,.25)
        self.assertFalse(t.requires_grad)
        torch.testing.assert_close(t[:,1:],z[:,1:])
        torch.testing.assert_close(t.softmax(-1)[:,0],z.softmax(-1)[:,0].lerp(p,.25))
        self.assertTrue(torch.isfinite(depth_target(z,y,p,1.)).all())

    def test_normalization(self):
        z = torch.zeros(3,4,requires_grad=True)
        for mode in ['trust','gap']:
            w = precision_weight(z,torch.arange(3),torch.tensor([1.,0.,.5]),mode)
            self.assertFalse(w.requires_grad)
            torch.testing.assert_close(w.mean(),torch.tensor(1.))
            self.assertGreater(w[0],w[1])
            torch.testing.assert_close(precision_weight(z,torch.arange(3),torch.zeros(3),mode),torch.ones(3))
