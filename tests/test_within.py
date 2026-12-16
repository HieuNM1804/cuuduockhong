import unittest
import torch
from src.modality import within_class_targets, transfer_alternatives


class WithinTests(unittest.TestCase):
    def test_shared_center_and_residual(self):
        y = torch.tensor([1, 0, 1, 0])
        banks = [torch.tensor([[1., 2., 3.], [7., 1., 0.]]), torch.eye(3)[:2]]
        delta = torch.arange(12.).reshape(4, 3)
        ts = [(b[y] + (i+1)*delta).requires_grad_() for i,b in enumerate(banks)]
        center = (banks[0][y]+banks[1][y])*.5
        for r in (0., .5, 1.):
            out = within_class_targets(ts,y,banks,r)
            for i,t in enumerate(out):
                torch.testing.assert_close(t,center+r*(i+1)*delta)
                self.assertFalse(t.requires_grad)
        with self.assertRaises(ValueError):
            within_class_targets(ts,y,banks,-.1)

    def test_exclude_true_and_independence(self):
        torch.manual_seed(81)
        y = torch.arange(4)
        banks = [torch.randn(4,4) for _ in range(2)]
        ts = [torch.randn(4,4) for _ in range(2)]
        ss = [torch.randn(4,4,requires_grad=True) for _ in range(2)]
        target = within_class_targets(ts,y,banks,1.)
        transfer_alternatives(ss,target,y,{'cross_weight':0.,'adaptive':False}).backward()
        for s in ss:
            self.assertTrue(torch.isfinite(s.grad).all())
            self.assertEqual(s.grad.diag().abs().sum().item(),0.)
        ts[1].add_(1.)
        torch.testing.assert_close(target[0],within_class_targets(ts,y,banks,1.)[0])
