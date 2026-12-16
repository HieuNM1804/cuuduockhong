import unittest
import torch
from src.gallery import class_means, gallery_target


class GalleryTest(unittest.TestCase):
    def test_class_mean(self):
        q = torch.tensor([[1.,0.],[0.,1.],[2.,0.]])
        y = torch.tensor([1,1,0])
        torch.testing.assert_close(class_means(q,y,2),torch.tensor([[1.,0.],[.5,.5]]))
        with self.assertRaises(ValueError):
            class_means(q,y,3)

    def test_mass(self):
        torch.manual_seed(32)
        t = torch.randn(17,8,requires_grad=True)
        y = torch.arange(17)%8
        q = torch.randn(17,11,requires_grad=True)
        g = torch.randn(8,11,requires_grad=True)
        torch.testing.assert_close(gallery_target(t,q,g,y,0.),t)
        z = gallery_target(t,q,g,y,1.)
        self.assertFalse(z.requires_grad)
        a,b = [x.softmax(-1).gather(1,y[:,None]) for x in [z,t]]
        torch.testing.assert_close(a,b)
        self.assertGreater((z-t).abs().sum().item(),0)
        self.assertTrue(torch.isfinite(gallery_target(t,q,torch.zeros_like(g),y,1.)).all())
