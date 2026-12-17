import unittest
import torch
from torch.nn.functional import normalize
from src.concept_order import normal, disagreement, concept_order, rotation_response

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

    def test_plane(self):
        torch.manual_seed(16)
        q,g,a,b = [normalize(torch.randn(n, 11)) for n in (4,9,7,7)]
        ids = (q @ g.T).topk(5).indices
        for centered in (False, True):
            y = rotation_response(q,g,a,b,ids,centered)
            x,z = (normalize(t-t.mean(0)) if centered else t for t in (a,b))
            u = x[2]
            v = normalize(z[2] - (u @ z[2])*u,dim=0)
            def score(t):
                import math
                r=(q@u)[:,None]*u + (q@v)[:,None]*v
                h=(q@u)[:,None]*v - (q@v)[:,None]*u
                moved=q+(math.cos(t)-1)*r+math.sin(t)*h
                torch.testing.assert_close(moved.norm(dim=1), q.norm(dim=1))
                scores=(moved @ g.T).gather(1,ids)
                return scores[:,:1]-scores[:,1:]
            torch.testing.assert_close(y[...,2],(score(.002)-score(-.002))/.004,atol=1e-4,rtol=.001)
            torch.testing.assert_close(rotation_response(q,g,a,a,ids,centered),torch.zeros_like(y))

    def test_permuted_response(self):
        torch.manual_seed(7)
        p,q,a,b = [torch.randn(n,12,requires_grad=True) for n in (8,8,6,6)]
        f = (p,q,p.detach(),q.detach(),None,a,b,a.detach(),b.detach())
        for mode in ('rotation','centered_rotation','slope'):
            self.assertLess(concept_order(f,{'concept_order':mode}).item(),1e-5)
            z = concept_order(f,{'concept_order':mode,'permute_concepts':True})
            self.assertGreater(z.item(),.05)
            g = torch.autograd.grad(z,(p,q,a,b),allow_unused=True)
            self.assertTrue(all(torch.isfinite(t).all() and t.abs().sum()>0 for t in g[:2]))
            self.assertEqual(g[2:],(None,None))
