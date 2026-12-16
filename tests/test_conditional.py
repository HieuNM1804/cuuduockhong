import torch
import unittest
from src.conditional import conditional_logits


class NeighborTest(unittest.TestCase):
    def test_mask(self):
        keys=torch.eye(3)
        values=torch.tensor([[1.,0.],[0.,1.],[100.,100.]])
        ref=keys,torch.tensor([0,0,1]),values
        labels=torch.tensor([0,0,0])
        uniform=conditional_logits(keys,labels,ref,0)
        torch.testing.assert_close(uniform,torch.full((3,2),.5))
        top=conditional_logits(keys,labels,ref,.01)
        torch.testing.assert_close(top[:2],torch.eye(2))
        torch.testing.assert_close(top[2],uniform[2])
        self.assertFalse(conditional_logits(keys.requires_grad_(),labels,ref,.02).requires_grad)
