import unittest
import torch
from torch.nn.functional import normalize
from src.concept_order import normal, disagreement, concept_order

class ConceptTests(unittest.TestCase):
    def test_geometry(self):
        torch.manual_seed(18)
        s, p, a = [normalize(torch.randn(n, 16)) for n in (3, 7, 9)]
        idx = (s @ p.T).topk(4).indices
        y = normal(s,p,a,idx,'tangent',.5)
        edit = torch.randn(9)
        direction = .5 * edit @ (a-a.mean(0))
        def score(t):
            u = (normalize(s + t * direction) @ p.T).gather(1,idx)
            return u[:,:1] - u[:,1:]
        torch.testing.assert_close(y[...,0],score(0),atol=1e-6,rtol=0)
        torch.testing.assert_close(y[...,1:] @ edit, (score(.001)-score(-.001))/.002, atol=.0002,rtol=.001)
        self.assertLess(disagreement(y,y),1e-6)
        self.assertAlmostEqual(disagreement(y,-y).item(),1.,places=5)

    def test_gradient(self):
        torch.manual_seed(32)
        f = [torch.randn(n,d,requires_grad=True) for n,d in [(8,12),(8,12),(8,18),(8,18),(1,1),(6,12),(6,12),(6,18),(6,18)]]
        for mode in ('tangent','flat','slope','permute','reverse'):
            z = concept_order(f,{'concept_order':mode})
            g = torch.autograd.grad(z,f,allow_unused=True)
            for v in g[:2]: self.assertTrue(torch.isfinite(v).all() and v.abs().sum() > 0)
            self.assertTrue(all(x is None for x in g[2:]))
