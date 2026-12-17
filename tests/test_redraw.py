import unittest
import torch
from src.redraw import ids, peers, crossfit, shuffled_groups

class RedrawTests(unittest.TestCase):
    def test_reference(self):
        g, c = ids(['a/m-1.png','a/m-3.png','b/m-1.png','b/m-2.png','a/l-1.png','a/l-2.png'], ['a/m.jpg','b/m.jpg'])
        self.assertEqual(g.tolist(), [0,0,1,1,2,3])
        x = torch.arange(6.).view(-1,1)
        y, v = peers(x,g)
        self.assertEqual(y.flatten().tolist(), [1.,0.,3.,2.,4.,5.])
        self.assertEqual(v.tolist(), [True]*4+[False]*2)
        s = shuffled_groups(g,c)
        for k in c.unique():
            self.assertEqual(sorted(g[c==k].tolist()), sorted(s[c==k].tolist()))

    def test_disjoint(self):
        x = torch.arange(32.).view(16,2).double()
        g = torch.arange(8).repeat_interleave(2)
        y, valid = peers(x,g)
        pred = crossfit(x,y,g,valid)
        y[g==1] += 100
        z = crossfit(x,y,g,valid)
        torch.testing.assert_close(pred[g==1],z[g==1])
        self.assertTrue(torch.isfinite(z).all())
