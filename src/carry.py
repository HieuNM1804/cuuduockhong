"""Carry the image-dependent response of visual prompts to the next CLIP block."""
import torch
from torch.nn import functional as F
from src.modality import unit, transfer_alternatives


def inject(fresh, response, strength):
    # Scale relative to the new prompt. Normalization is per token and example.
    scale = fresh.float().std(-1,unbiased=False,keepdim=True).detach()
    direction = F.layer_norm(response.float(), (response.size(-1),))
    return fresh + (strength * scale * direction).to(fresh)


class Carry:
    def __init__(self, visual, tokens, strength, collect=False):
        self.visual = visual
        self.n = tokens
        self.strength = strength
        self.collect = collect
        self.readouts = []
        self.handles = []
        self.response = None
        for block in visual.transformer.resblocks:
            if strength:
                self.handles.append(block.register_forward_pre_hook(self.before))
            self.handles.append(block.register_forward_hook(self.after))

    def before(self, block, args):
        x, = args
        if self.response is None:
            return
        z = inject(x[-self.n:], self.response, self.strength)
        return (torch.cat((x[:-self.n],z)),)

    def after(self, block, args, output):
        tail = output[-self.n:]
        if block is self.visual.transformer.resblocks[-1]:
            self.response = None
            if self.collect and torch.is_grad_enabled():
                self.readouts.append(self.visual.ln_post(tail.mean(0)) @ self.visual.proj)
        elif self.strength:
            self.response = tail - args[0][-self.n:]

    def loss(self, features, labels, cfg):
        p,q = self.readouts
        self.readouts.clear()
        _,_,tp,tq,_,sq,sp,ttq,ttp = features
        students = [unit(q) @ unit(sq.detach()).T,unit(p) @ unit(sp.detach()).T]
        teachers = [unit(tq.detach()) @ unit(ttq.detach()).T,unit(tp.detach()) @ unit(ttp.detach()).T]
        return transfer_alternatives(students, teachers, labels, cfg)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.readouts.clear()
        self.response = None
