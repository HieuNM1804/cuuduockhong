import unittest
import torch
from src.modality import sketch_view, view_loss


class ViewTests(unittest.TestCase):
    def test_input_and_padding(self):
        x = torch.ones(8,3,96,96)
        x[:,:,45:50,45:50] = 0
        saved = x.clone()
        for view in ['identity','shift','mirror','orbit']:
            z = sketch_view(x, view)
            torch.testing.assert_close(x, saved)
            torch.testing.assert_close(z.sum((-1,-2)), x.sum((-1,-2)))
            self.assertTrue(z[:,:,:,0].eq(1).all())
            self.assertTrue(z[:,:,0,:].eq(1).all())
        torch.testing.assert_close(sketch_view(sketch_view(x,'mirror'),'mirror'),x)
        with self.assertRaises(ValueError):
            sketch_view(x, 'rotate')

    def test_only_extra_student_receives_gradients(self):
        aux = torch.randn(4,9,requires_grad=True)
        features = [torch.randn(*s,requires_grad=True) for s in [(4,9),(4,9),(4,11),(4,11),(1,),
                                                                (6,9),(6,9),(6,11),(6,11)]]
        for target in ['full','alternatives']:
            aux.grad = None
            loss = view_loss(aux,features,torch.arange(4),dict(view_target=target))
            loss.backward()
            self.assertTrue(torch.isfinite(aux.grad).all())
            self.assertGreater(aux.grad.abs().sum().item(),0)
            self.assertTrue(all(x.grad is None for x in features))

    def test_scale(self):
        x = torch.ones(8,3,96,96)
        x[:,:,45:50,45:50] = 0
        z = sketch_view(x, 'scale')
        self.assertTrue(torch.isfinite(z).all())
        self.assertLess(z.amin((-2,-1)).max().item(),.01)
        self.assertTrue(z[:,:,:,0].eq(1).all())
        self.assertTrue(z[:,:,0,:].eq(1).all())
