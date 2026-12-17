import unittest
import torch
from torch.nn.functional import normalize
from src.occupancy import Gallery, inclusion, readout


class SetTests(unittest.TestCase):
    def test_budget(self):
        torch.manual_seed(36)
        x = torch.rand(4, 24, dtype=torch.double, requires_grad=True)
        v = torch.randn_like(x)
        y = inclusion(x, 5, .08)
        torch.testing.assert_close(y.sum(1), torch.ones_like(y[:,0]), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(y, inclusion(x+1., 5, .08), atol=1e-6, rtol=1e-5)
        g, = torch.autograd.grad((y*v).sum(),x)
        self.assertLess(g.sum(1).abs().max(),1e-9)
        def f(t): return (inclusion(x+t*v,5,.08)*v).sum()
        torch.testing.assert_close((f(.001)-f(-.001))/.002, (g*v).sum(), atol=.003, rtol=.001)

    def test_memory(self):
        torch.manual_seed(2)
        for mode in ('language','index','roll','softmax'):
            bank = Gallery(dict(memory=8, set_size=3, set_tau=.12, occupancy=mode))
            for i in range(3):
                f = [torch.randn(n,d,requires_grad=True) for n,d in ((4,9),(4,9),(4,12),(4,12),(1,1),(1,1),(1,1),(1,1),(6,12))]
                z = bank(f)
                where = (i%2)*4
                for j, branch in enumerate([0,2]):
                    torch.testing.assert_close(bank.bank[j][where:where+4],normalize(f[branch]))
                code = (normalize(f[2]) @ normalize(f[8]).T / .035).softmax(1)
                torch.testing.assert_close(bank.bank[2][where:where+4],code)
                if i==0:
                    self.assertEqual(z.item(),0.)
                    continue
                z.backward()
                self.assertTrue(torch.isfinite(f[1].grad).all() and f[1].grad.abs().sum()>0)
                self.assertTrue(all(t.grad is None for j,t in enumerate(f) if j!=1))

    def test_exchangeable(self):
        a = torch.tensor([[.9,.4,.1,.2]])
        b = torch.tensor([[.4,.9,.1,.2]])
        code = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        self.assertLess(readout(a,b,code,2,.1,'language'),1e-7)
        self.assertGreater(readout(a,b,code,2,.1,'index'),0.)
