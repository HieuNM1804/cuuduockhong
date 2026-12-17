import unittest
from types import SimpleNamespace
import torch
from src.cue_channel import CueChannel, states, paired, scores, estimate, table_variant

class CueTests(unittest.TestCase):
    def test_bins(self):
        x=torch.tensor([[-1.,-.65,0.,.65,1.]])
        self.assertEqual(states(x).argmax(2).tolist(),[[0,1,1,1,2]])
        s=states(x,True)
        self.assertTrue(s.min()>=0)
        torch.testing.assert_close(s.sum(-1),torch.ones_like(x))

    def test_exact_null(self):
        q,p=states(torch.randn(2,14,6).flatten(0,1)).chunk(2)
        torch.testing.assert_close(estimate(q,p,p),torch.zeros(6,3,3))
        h=torch.randn(6,3,3)
        a=scores(q,p,h.expand(len(q),-1,-1,-1))
        torch.testing.assert_close(a.diagonal(dim1=0,dim2=2).T,paired(q,p,h))
        self.assertEqual(int(table_variant(h,'omit')[:,1,:].count_nonzero()),0)

    def test_fold_isolation(self):
        torch.manual_seed(42)
        paths=[f'c{i}/r{j}' for i in range(8) for j in range(5)]
        ds=SimpleNamespace(all_photo_paths=[p+'.jpg' for p in paths],
                           all_sketches_path=[p+f'-{k}.png' for p in paths for k in range(3)])
        r=SimpleNamespace(dataset=ds,ts=torch.randn(120,19),tp=torch.randn(40,19))
        banks=[torch.randn(2,8,5,d) for d in (11,19)]
        ref=CueChannel(r,banks)
        r.ts[:15]*=-1
        r.tp[:5]*=-1
        ctrl=CueChannel(r,banks)
        torch.testing.assert_close(ref.h[0],ctrl.h[0])
        self.assertEqual(ref.stats['eligible'],120)
        for mode in ('matched','reverse','symmetric','linear','shuffle','omit'):
            f=[torch.randn(8,11,requires_grad=True) for _ in range(2)]
            ids=[torch.arange(8)*i for i in (15,5)]
            ref.loss(f,ids,dict(cue=mode,photo_ratio=5)).backward()
            for t in f:self.assertTrue(t.grad.isfinite().all() and t.grad.norm()>0)
