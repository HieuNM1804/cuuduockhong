import unittest
import torch
from torch.nn.functional import normalize
from src.modality import grounded_text, build_grounding, modality

class GroundingTest(unittest.TestCase):
    def test_zero_and_shift(self):
        x, v = torch.randn(8, 11), torch.randn(8, 11)
        torch.testing.assert_close(grounded_text(x, v, 0.), normalize(x))
        torch.testing.assert_close(grounded_text(x, v, .35), grounded_text(x, v + 3., .35))

    def test_bank(self):
        from types import SimpleNamespace
        m = SimpleNamespace(classnames=['a','b'], clip_model=SimpleNamespace(encode_image=lambda b:b))
        feats = torch.randn(2, 4, 3)
        y = torch.tensor([[0,0,1,1],[1,0,0,1]])
        banks = build_grounding(m, (feats, feats, feats, feats, y))
        torch.testing.assert_close(banks['ph'][0][1], normalize(feats[y==1]).mean(0))
        with self.assertRaises(ValueError):
            build_grounding(m, (feats, feats, feats, feats, y*0))

    def test_opposite_only(self):
        p,s,tp,ts = [torch.randn(4,d,requires_grad=True) for d in (6,6,8,8)]
        text = [torch.randn(3,d) for d in (6,6,8,8)]
        bank = {k:[torch.randn(3,d) for d in (6,8)] for k in ('sk','ph')}
        f = (p,s,tp,ts,True,*text)
        kw = dict(ground=.4,ph_w=0)
        value = modality(f,kw,grounding=bank)
        bank['sk'] = [torch.randn_like(x) for x in bank['sk']]
        torch.testing.assert_close(value, modality(f,kw,grounding=bank))
        value.backward()
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertIsNone(ts.grad)
        self.assertIsNone(tp.grad)
