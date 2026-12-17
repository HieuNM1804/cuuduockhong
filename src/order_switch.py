"""Distill changes in ordinal comparisons under a real change of drawing."""
import torch
from torch.nn.functional import normalize, cosine_similarity


def scores(a,b,g,frame=None,shift=False):
    x=normalize(torch.cat((a,b)).float())
    y=normalize(g.float())
    if frame is not None:
        x,y=x@frame.T,y@frame.T
        if shift:
            y=y.roll(1,1)
    return (x@y.T).chunk(2)


def events(a,b,hard=False):
    # All ordered pairs. The diagonal contributes zero. Each direction has equal weight.
    def compare(x):
        d=x[:,:,None]-x[:,None,:]
        if hard:
            return d.sign()
        scale=x.std(1,correction=0).clamp_min(1.e-5)
        return (d/scale[:,None,None]).tanh()
    return ((compare(a)-compare(b))*.5).flatten(1)


def discrepancy(pred,ref,mode):
    active=ref.square().sum(1)>1e-8
    if mode=='unsigned':
        pred,ref=pred.abs(),ref.abs()
    elif mode=='count':
        # Equivalent to cosine on sorted magnitudes with hard teacher switches (no ties).
        pred=pred.abs().sort(1).values
        ref=ref.abs().sort(1).values
    elif mode not in ('signed','shuffle','smooth'):
        raise ValueError(mode)
    loss=1-cosine_similarity(pred,ref,dim=1,eps=1e-6)
    return (loss*active).sum()/active.sum().clamp_min(1)


def switch_loss(a,b,g,ta,tb,tg,frames,cfg):
    mode=cfg['order_switch']
    with torch.no_grad():
        x,y=scores(ta,tb,tg)
        if mode=='shuffle':
            x,y=x.roll(1,1),y.roll(1,1)
        ref=events(x,y,hard=mode!='smooth')
    view=cfg['redraw_rank']
    if view not in ('raw','text','roll') or cfg['redraw_branch']!='split':
        raise ValueError('Use split gradients and a supported projection')
    basis=None if view=='raw' else frames['text']
    def dist(u,v,p):
        return discrepancy(events(*scores(u,v,p,basis,view=='roll')),ref,mode)
    return dist(a,b,g.detach())+cfg['photo_ratio']*dist(a.detach(),b.detach(),g)
