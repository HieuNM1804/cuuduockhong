"""Adjust text targets in the direction indicated by sketch-to-photo KD."""
import torch
from torch.nn.functional import normalize


def sym_grad(student, target):
    """Exact symmetric KL derivative per row, before the batch mean."""
    p = student.softmax(-1)
    residual = student - target
    return .5 * (p - target.softmax(-1) + p * (residual - (p*residual).sum(-1,keepdim=True)))


@torch.no_grad()
def text_cost(features, temperature=.07):
    """Tangent-space sensitivities of the existing retrieval objective."""
    p, q, tp, tq, _, sq, sp = features[:7]
    q,p,tq,tp = [normalize(x.float()) for x in (q,p,tq,tp)]
    g = sym_grad((q @ p.T)/temperature,(tq @ tp.T)/temperature)
    def tangent(x, grad, text):
        grad = grad - (x*grad).sum(-1,keepdim=True)*x
        return grad @ normalize(text.float()).T
    return tangent(q,g @ p,sq), tangent(p,g.T @ q,sp)


@torch.no_grad()
def reconcile(student, teacher, cost):
    """Minimum nonnegative tilt that makes the symmetric KL direction compatible.

    Along t - a*c the doubled directional derivative is monotone. Its
    slope equals Var_student(c) + Var_tilted_teacher(c). Center and scale
    c to keep the search independent of the retrieval gradient norm.
    """
    student,teacher = student.float(),teacher.float()
    c = cost.float() - cost.float().mean(-1,keepdim=True)
    c = c / c.abs().amax(-1,keepdim=True).clamp_min(1e-12)
    p = student.softmax(-1)
    u = c - (p*c).sum(-1,keepdim=True)
    var = (p*u.square()).sum(-1,keepdim=True)
    fixed = (p*u*(student-teacher)).sum(-1,keepdim=True)
    def gap(a):
        return fixed + a*var - (u*(teacher-a*c).softmax(-1)).sum(-1,keepdim=True)
    lo = torch.zeros_like(var)
    hi = (-gap(lo)).clamp_min(0)/var.clamp_min(1e-10)
    # Extreme saturation can make the variance bound very loose.
    hi = torch.minimum(hi, torch.full_like(hi, 64.))
    for _ in range(16):
        mid = (lo+hi)/2
        left = gap(mid) >= 0
        hi = torch.where(left, mid, hi)
        lo = torch.where(left, lo, mid)
    return teacher - hi*c
