"""Inject the projected intermediate class token into late visual prompts."""
import torch
from src.modality import unit, transfer_alternatives
from src.carry import inject


class Feedback:
    """Read block eight of B/32 once and condition its four remaining blocks."""
    def __init__(self, visual, tokens, strength, collect=False):
        blocks = visual.transformer.resblocks
        if len(blocks) != 12 or tokens < 1:
            raise ValueError('Expected a prompted twelve-block visual encoder')
        self.visual = visual
        self.n = tokens
        self.strength = strength
        self.collect = collect
        self.readouts = []
        self.direction = None
        self.handles = [blocks[7].register_forward_hook(self.read)]
        if strength:
            self.handles.extend(block.register_forward_pre_hook(self.write) for block in blocks[8:])

    def read(self, block, args, output):
        v = self.visual
        z = unit(v.ln_post(output[0]) @ v.proj)
        if self.collect and torch.is_grad_enabled():
            self.readouts.append(z)
        if self.strength:
            self.direction = (z @ v.proj.float().T).unsqueeze(0)

    def write(self, block, args):
        x, = args
        prompt = inject(x[-self.n:], self.direction, self.strength)
        if block is self.visual.transformer.resblocks[-1]:
            self.direction = None
        return (torch.cat((x[:-self.n], prompt)),)

    def loss(self, features, labels, cfg):
        p, q = self.readouts
        self.readouts.clear()
        _, _, tp, tq, _, sq, sp, ttq, ttp = features
        student = [q @ unit(sq.detach()).T, p @ unit(sp.detach()).T]
        teacher = [unit(tq.detach()) @ unit(ttq.detach()).T,
                   unit(tp.detach()) @ unit(ttp.detach()).T]
        return transfer_alternatives(student, teacher, labels, cfg)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.readouts.clear()
        self.direction = None
