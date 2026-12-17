import unittest
import torch
from src.inbound import votes, profile, within, derange, contrast_loss

class InboundTests(unittest.TestCase):
    def test_slots(self):
        rank=torch.tensor([[2,0],[0,1],[1,2]])
        labels=torch.tensor([1,0,1])
        a=votes(rank,labels,4,2)
        self.assertEqual(a.tolist(),[[1,1],[1,1],[0,2],[0,0]])
        prior=torch.tensor([.4,.6])
        b=a.flip(1)
        t=profile(a,b,prior,'boundary')
        torch.testing.assert_close(t,-profile(a,b,prior,'reverse'))
        torch.testing.assert_close(t.sum(1),torch.zeros(4))
        self.assertEqual(float(t[-1].abs().sum()),0.)

    def test_permutation(self):
        labels=torch.tensor([0,2,1,0,1,2,1])
        z=torch.randn(7,3)
        ids=derange(labels)
        self.assertTrue(torch.equal(labels[ids],labels))
        self.assertFalse((ids==torch.arange(7)).any())
        self.assertTrue(torch.equal(ids.sort().values,torch.arange(7)))
        y=within(z,labels)
        for i in range(3):
            torch.testing.assert_close(y[labels==i].mean(0),torch.zeros(3),atol=1e-6,rtol=0)

    def test_gradient(self):
        x=torch.randn(6,7,requires_grad=True)
        text=torch.randn(3,7,requires_grad=True)
        t=torch.randn(6,3,requires_grad=True)
        ids=torch.arange(6)
        self.assertEqual(contrast_loss(x,text,t,ids,ids).item(),0.)
        self.assertEqual(contrast_loss(x,text,t,ids*0,ids%3).item(),0.)
        contrast_loss(x,text,t,ids,ids%3).backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.norm()>0)
        self.assertIsNone(text.grad)
        self.assertIsNone(t.grad)
