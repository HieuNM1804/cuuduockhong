"""Distill the semantics of a fixed-size retrieval set over seen photos."""
import torch
from torch.nn.functional import normalize


def inclusion(logits, count, tau):
    """Relaxed top-k. Include the implicit derivative of the shared threshold."""
    if tau <= 0 or not 0 < count < logits.shape[1]:
        raise ValueError('Invalid budget or temperature')
    with torch.no_grad():
        left = logits.amin(1, keepdim=True) - 20*tau
        right = logits.amax(1, keepdim=True) + 20*tau
        for _ in range(22):
            mid = .5*(left+right)
            high = ((logits-mid)/tau).sigmoid().sum(1, keepdim=True) > count
            left, right = torch.where(high,mid,left), torch.where(high,right,mid)
        cut = (left+right)*.5
        v = ((logits-cut)/tau).sigmoid()
        jac = v * (1-v)
        jac = jac / jac.sum(1,keepdim=True).clamp_min(1e-12)
    delta = ((logits-logits.detach())*jac).sum(1,keepdim=True)
    return ((logits-cut-delta)/tau).sigmoid()/count


def readout(s, t, language, count, tau, mode):
    if mode == 'softmax':
        x,y = (s/tau).softmax(-1), (t.detach()/tau).softmax(-1)
    else:
        x = inclusion(s,count,tau)
        y = inclusion(t.detach(),count,tau)
    if mode != 'index':
        code = language.detach()
        if mode == 'roll':
            code = code.roll(1,0)
        x,y = x @ code, y @ code
    x, y = x.clamp_min(1e-9), y.clamp_min(1e-9)
    return ((x-y)*(x.log()-y.log())).sum(-1).mean()*.5


class Gallery:
    def __init__(self, cfg):
        self.cfg = cfg
        self.slots = cfg.get('memory', 8192)
        self.count = cfg.get('set_size', 22)
        self.pos = self.filled = 0
        self.bank = None

    def __call__(self, features):
        p,q,u,t = features[:4]
        with torch.no_grad():
            code = (normalize(u.float()) @ normalize(features[8].float()).T / .035).softmax(1)
            current = (normalize(p.float()),normalize(u.float()),code)
            if self.bank is None:
                if self.slots % len(p):
                    raise ValueError('Use whole batches')
                self.bank = [z.new_empty((self.slots,z.size(1))) for z in current]
            for bank,z in zip(self.bank,current):
                bank[self.pos:self.pos+len(z)].copy_(z)
            self.pos = (self.pos+len(p)) % self.slots
            self.filled = min(self.filled+len(p),self.slots)
        if self.filled < self.slots:
            return q.new_zeros((), dtype=torch.float32)
        g,h,code = self.bank
        return readout(normalize(q.float()) @ g.T, normalize(t.detach().float()) @ h.T,
                       code,self.count,self.cfg.get('set_tau', .008),self.cfg['occupancy'])
