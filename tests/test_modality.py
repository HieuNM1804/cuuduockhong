import unittest
from types import SimpleNamespace
import torch
from src.losses import loss_fn,relational_kd_loss
from src.modality import modality,transfer_alternatives


class TestModality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        r = lambda rows,cols: torch.randn(rows,cols,requires_grad=True)
        self.x = (r(6,9),r(6,9),r(6,13),r(6,13),True,r(4,9),r(4,9),r(4,13),r(4,13))
        self.y = torch.tensor([0,3,1,1,2,3])

    def test_identity(self):
        args = SimpleNamespace(lambda_domain=2.,lambda_modality=2.,kd_temperature=.07,
                               photo_text_kd_temperature=.15,sketch_text_kd_temperature=.02)
        baseline,parts = loss_fn(args,self.x)
        ph,sk,tp,ts = self.x[:4]
        dom = relational_kd_loss(sk,ph,ts,tp,.07)
        torch.testing.assert_close(dom,parts['domain_kd'])
        for cfg in ({'base':True},{}):
            m = modality(self.x,cfg,self.y)
            torch.testing.assert_close(2*dom+2*m,baseline)
            a = torch.autograd.grad(2*dom+2*m,(ph,sk),retain_graph=True)
            b = torch.autograd.grad(baseline,(ph,sk),retain_graph=True)
            for x,y in zip(a,b):
                torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-4)

    def test_teacher_is_frozen(self):
        loss = modality(self.x,{'tail':.8,'mix':.42},self.y)
        loss.backward()
        for x in self.x[:2]:
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(float(x.grad.norm()),0)
        for i in (2,3,7,8):self.assertIsNone(self.x[i].grad)

    def test_exclusion(self):
        s,t = [torch.randn(2,6,4,requires_grad=True) for _ in range(2)]
        loss = transfer_alternatives(s,t,self.y,{})
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad[:,torch.arange(6),self.y].abs().max().item(),0)
        with torch.no_grad():
            s[:,torch.arange(6),self.y] = 9
            t[:,torch.arange(6),self.y] = -1
            torch.testing.assert_close(loss,transfer_alternatives(s,t,self.y,{}))

    def test_without_coupling(self):
        logits=torch.randn(2,6,4)
        val=transfer_alternatives(logits,logits,self.y,{'cross_weight':0})
        torch.testing.assert_close(val,torch.zeros_like(val),rtol=0,atol=1.e-5)

    def test_variant_preserves_domain(self):
        args = SimpleNamespace(lambda_domain=2., lambda_modality=2., kd_temperature=.07,
                               photo_text_kd_temperature=.15, sketch_text_kd_temperature=.02,
                               margin_weight=.4, tail_weight=.25, semantic_weight=.25)
        _, ref = loss_fn(args, self.x)
        reference = torch.autograd.grad(ref['domain_kd'], self.x[:2], retain_graph=True)
        for variant in ('tail','margin','both','semantic'):
            args.modality_variant = variant
            total, parts = loss_fn(args, self.x, self.y)
            torch.testing.assert_close(ref['domain_kd'], parts['domain_kd'], rtol=0, atol=0)
            for a,b in zip(reference,torch.autograd.grad(parts['domain_kd'],self.x[:2],retain_graph=True)):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            total.backward(retain_graph=True)
            for i in (2,3,7,8):self.assertIsNone(self.x[i].grad)

    def test_one_sided_margin(self):
        from src.modality import margin_transfer
        teacher = torch.tensor([[.12, .06, .0]], requires_grad=True)
        student = torch.tensor([[.15, .14, .0]], requires_grad=True)
        loss = margin_transfer(student, teacher, torch.tensor([0]), {})
        loss.backward()
        self.assertLess(student.grad[0,0],0)
        self.assertGreater(student.grad[0,1],0)
        self.assertEqual(student.grad[0,2],0)
        self.assertIsNone(teacher.grad)
