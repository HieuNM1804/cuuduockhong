import unittest

import torch
from src.coverage import depth_target, prefix_distribution, prefix_target
from src.modality import divergence


class PrefixTests(unittest.TestCase):
    def test_exact_probabilities(self):
        y = torch.tensor([0, 1, 2])
        ranked = torch.tensor([[0,1,0,2], [2,0,0,2], [2,2,2,2]])
        actual = prefix_distribution(ranked, y, 3)
        expected = torch.tensor([[5/6,1/6,0.], [.5,0.,.5], [0.,0.,1.]])
        torch.testing.assert_close(actual, expected)
        empirical = prefix_distribution(ranked, y, 3, 'precision')
        torch.testing.assert_close(empirical[0], torch.tensor([.5,.25,.25]))
        torch.testing.assert_close(empirical[1:], expected[1:])

    def test_same_true_mass_as_scalar_calibration(self):
        generator = torch.Generator().manual_seed(17)
        y = torch.arange(7).repeat(2)
        ranked = torch.randint(7, (14,200), generator=generator)
        z = torch.randn((14,7), generator=generator, requires_grad=True)
        mask = ranked.eq(y[:,None]).float()
        for stat in ('ap', 'precision'):
            scalar = mask.mean(1)
            if stat == 'ap':
                scalar = (mask.cumsum(1)*mask/torch.arange(1,201)).sum(1)/mask.sum(1).clamp_min(1)
            reference = depth_target(z,y,scalar,.25).softmax(-1)
            target = prefix_target(z,y,ranked,.25,stat)
            self.assertFalse(target.requires_grad)
            torch.testing.assert_close(target.softmax(-1).gather(1,y[:,None]),
                                       reference.gather(1,y[:,None]))
            self.assertGreater(float((target.softmax(-1)-reference).abs().max()), .001)
        student = torch.randn_like(z, requires_grad=True)
        divergence(student,target).backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNone(z.grad)

    def test_prefix_excludes_negatives_after_last_hit(self):
        labels = torch.tensor([0])
        a = torch.tensor([[1,0,2,0,1,1]])
        b = torch.tensor([[1,0,2,0,2,2]])
        torch.testing.assert_close(prefix_distribution(a,labels,3),prefix_distribution(b,labels,3))
        z = torch.tensor([[1.,-2.,3.]])
        torch.testing.assert_close(prefix_target(z,labels,a,0.).softmax(-1), z.softmax(-1))
        self.assertTrue(torch.isfinite(prefix_target(z,labels,a,1.)).all())
        with self.assertRaises(ValueError):
            prefix_target(z,labels,a,1.5)
        with self.assertRaises(ValueError):
            prefix_distribution(a,labels,3,'bad')
