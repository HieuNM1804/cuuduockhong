import unittest
import torch
from src.modality import route_targets, transfer_alternatives
from src.ablate import joint_score

class RouteTest(unittest.TestCase):
    def setUp(self):
        self.y=torch.tensor([0,1,2,1,3])
        self.text=[torch.randn(5,6) for _ in range(2)]
        self.img=[torch.randn(5,7) for _ in range(2)]
        c=torch.arange(5)[None]
        self.cols=c+(c>=self.y[:,None]).long()

    def test_uniform_teacher_falls_back_to_pool(self):
        q,g=[torch.ones_like(z) for z in self.img]
        targets=route_targets(self.text,(q,g),self.y,self.cols,{'route':1})
        pooled=(sum(self.text)/2).gather(1,self.cols)/.035
        for x in targets:
            torch.testing.assert_close(x,pooled,atol=1.e-5,rtol=1.e-5)

    def test_uniform_with_large_logits_and_repeated_classes(self):
        text = [torch.arange(30).view(5,6).float(), torch.eye(5,6)]
        images = [torch.ones(5,7)] * 2
        for y in (self.y,torch.zeros_like(self.y)):
            cols = torch.arange(5)[None]
            cols = cols + (cols>=y[:,None]).long()
            target = route_targets(text,images,y,cols,{'route':1,'route_temp':1.e-5})
            for x in target:
                torch.testing.assert_close(x, (sum(text)/2).gather(1,cols)/.035, rtol=0, atol=0)

    def test_gradient_and_mask(self):
        t=[x.requires_grad_() for x in self.text]
        v=[x.requires_grad_() for x in self.img]
        s=[torch.randn_like(x,requires_grad=True) for x in t]
        loss=transfer_alternatives(s,t,self.y,{'route':1},v)
        loss.backward()
        for x in t+v:self.assertIsNone(x.grad)
        for x in s:
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(x.grad.gather(1,self.y[:,None]).abs().sum().item(),0)

    def test_stop(self):
        self.assertGreater(joint_score(dict(repo_map=.82,repo_p=.80)),joint_score(dict(repo_map=.84,repo_p=.799)))
