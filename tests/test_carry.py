import unittest
import torch
from clip.model import VisionTransformer
from src.carry import Carry, inject


class CarryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.m = VisionTransformer(32, 8, 32, 3, 4, 16).eval()
        self.tokens = [torch.randn(3,32,requires_grad=True) for _ in range(3)]

    def forward(self, img):
        return self.m(img,self.tokens[0],self.tokens[1:])

    def test_no_state_and_removal(self):
        x = torch.randn(4,3,32,32)
        ref = self.forward(x)
        h = Carry(self.m,3,.35)
        y = self.forward(x)
        self.assertIsNone(h.response)
        torch.testing.assert_close(self.forward(x[:1]),y[:1],rtol=1e-4,atol=1.e-5)
        self.assertTrue((y-ref).abs().max()>1.e-5)
        h.close()
        torch.testing.assert_close(self.forward(x),ref)

    def test_auxiliary(self):
        h = Carry(self.m,3,.35,True)
        p,q=[self.forward(torch.randn(4,3,32,32)) for _ in range(2)]
        t=[torch.randn(4,20) for _ in range(2)]
        a=[torch.randn(5,k) for k in [16,16,20,20]]
        loss=h.loss((p,q,*t,True,*a),torch.arange(4),{})
        self.assertEqual(len(h.readouts),0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in self.tokens))
        h.close()
