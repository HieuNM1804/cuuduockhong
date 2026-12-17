import unittest
import torch
from src.redraw_rank import partners, axes, changes, match

class RedrawRank(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x,self.y,self.g = torch.randn(3,6,12)

    def test_peers(self):
        g = torch.tensor([2,2,1,2,1,0])
        self.assertEqual(partners(g,0).tolist(),[1,3,4,0,2,5])
        self.assertEqual(partners(g,1).tolist(),[3,0,4,1,2,5])
        self.assertTrue(torch.equal(g,g[partners(g,4)]))

    def test_frame(self):
        f=axes(self.g)
        torch.testing.assert_close(f@f.T,torch.eye(6),atol=2e-6,rtol=1e-5)
        with self.assertRaises(ValueError): axes(torch.ones(2,12))

    def test_differences(self):
        a,b,g=self.x,self.y,self.g
        z=changes(a,b,g)
        d=torch.nn.functional.normalize(a)-torch.nn.functional.normalize(b)
        h=torch.nn.functional.normalize(g)
        torch.testing.assert_close(z[:,0]-z[:,2],d@(h[0]-h[2]))
        torch.testing.assert_close(changes(b,a,g),-z)
        self.assertLess(abs(match(a,b,g,a,b,g,torch.eye(12)).item()),1e-6)
        self.assertGreater(match(a,b,g,a,b,g,torch.eye(12),True).item(),.1)

    def test_grad(self):
        args=[torch.randn(6,12,requires_grad=True) for _ in range(6)]
        loss=match(*args,axes(self.g)); loss.backward()
        for p in args[:3]: self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)
        for p in args[3:]: self.assertIsNone(p.grad)
        self.assertEqual(match(self.x,self.x,self.g,self.y,self.y,self.g).item(),0.)

    def test_directed_gradients(self):
        from src.redraw_rank import directed
        frames=dict(text=axes(self.g),random=axes(self.x))
        args=[torch.randn(6,12,requires_grad=True) for _ in range(6)]
        def gradients(branch,mode='text',basis='random',ratio=1.):
            x=directed(*args,frames,dict(redraw_rank=mode,redraw_branch=branch,
                                     photo_basis=basis,photo_ratio=ratio))
            grad=torch.autograd.grad(x,args,allow_unused=True)
            self.assertEqual(grad[3:],(None,None,None))
            return grad[:3]
        both=gradients('both');sk=gradients('sketch');ph=gradients('photo','random')
        self.assertIsNone(sk[2]);self.assertEqual(ph[:2],(None,None))
        torch.testing.assert_close(sk[:2],both[:2]); torch.testing.assert_close(gradients('split',basis='text'),both)
        split=gradients('split',ratio=5.)
        torch.testing.assert_close(split[:2],sk[:2]);torch.testing.assert_close(split[2],5*ph[2])
        with self.assertRaises(ValueError): gradients('split','random','text')

    def test_disjoint(self):
        from src.redraw_rank import disjoint
        g = torch.tensor([0,1,0,1,2,2,2,4,4,3,3,5])
        c = torch.tensor([0]*7+[1]*4+[2])
        for step in (0,1):
            i = disjoint(g,c,step)
            self.assertTrue(torch.equal(i.sort().values,torch.arange(len(g))))
            self.assertTrue(torch.equal(c[i],c))
            self.assertEqual(i[-1].item(),11)
            self.assertTrue((g[i[:-1]]!=g[:-1]).all())
            self.assertTrue(torch.equal(i,disjoint(g,c,step)))
        with self.assertRaises(ValueError):
            disjoint(torch.tensor([0,0,0,1,1]),torch.zeros(5),0)
        with self.assertRaises(ValueError): disjoint(g,c,-1)

    def test_history_map(self):
        from src.scoremap import ScoreMap
        args = [torch.randn(24,12,requires_grad=True) for _ in range(6)]
        basis=axes(self.g)
        for mode in ['fit','placebo','transpose','polar_negative','permute','reverse']:
            m=ScoreMap(basis,mode,stride=1)
            loss=m(*args,5.)
            if mode not in ('permute','reverse'):
                torch.testing.assert_close(loss,6*match(*args,basis))
            grad=torch.autograd.grad(loss,args,allow_unused=True)
            self.assertTrue(all(torch.isfinite(x).all() for x in grad[:3]))
            self.assertEqual(grad[3:],(None,None,None))
            self.assertFalse(m.matrix.requires_grad)
            torch.testing.assert_close(m.matrix.T @ m.matrix,torch.eye(6),atol=2e-5,rtol=1e-5)

    def test_map_direction(self):
        from src.scoremap import ScoreMap
        b=torch.eye(6)
        m=ScoreMap(b,'fit',stride=2)
        target=b.roll(2,0)
        m.observe(b,b,target)
        torch.testing.assert_close(m.matrix,b)
        m.observe(b,b,target)
        torch.testing.assert_close(m.matrix,target)
        fresh=ScoreMap(b,'fit')
        torch.testing.assert_close(fresh.matrix,b)

    def test_fade(self):
        from src.redraw_rank import fade
        self.assertEqual([fade(e, j, 3) for e in range(3) for j in range(3)],
                         [1.,1.,1.,1.,.5,0.,0.,0.,0.])
        with self.assertRaises(ValueError): fade(1,3,3)
        self.assertAlmostEqual(sum(fade(1,j,899) for j in range(899)),449.5)
