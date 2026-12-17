"""Distill the contribution of each text cue to a two-query assignment."""
import torch
from torch.nn import functional as F


def swap(x):
    # x[i,k,j] measures cue k for sketch i and photo j.
    diagonal=x.diagonal(dim1=0,dim2=2).T
    return diagonal[:,:,None]+diagonal.T[None,:,:]-x-x.transpose(0,2)


@torch.no_grad()
def choices(features, labels, mode, count):
    p,q=[F.normalize(x.detach().float()) for x in features[2:4]]
    score=q@p.T
    gap=swap(score[:,None,:])[:,0]
    eligible=labels[:,None]!=labels[None,:]
    if mode=='all':
        return eligible
    if mode=='uniform':
        idx=torch.arange(len(labels),device=labels.device)
        # Class-blind cyclic selection with the same number of competitors.
        gap=(idx[None,:]-idx[:,None])%len(idx)
        gap=gap.float()
    elif mode=='easy':
        gap=-gap
    elif mode not in ('hard','scramble','single'):
        raise ValueError(mode)
    rivals=gap.masked_fill(~eligible,torch.inf).topk(min(count,len(labels)),largest=False).indices
    return torch.zeros_like(eligible).scatter_(1,rivals,True)&eligible


def align(candidate,teacher,mask,mode):
    def view(x):
        if mode=='single':
            x=x.diagonal(dim1=0,dim2=2).T[:,:,None]-x
        else:
            x=swap(x)
        return (x*mask[:,None,:]).flatten(1)
    target=view(teacher.detach())
    if mode=='scramble':
        target=view(teacher.detach().roll(1,1))
    active=target.norm(dim=1)>1e-6
    cost=1-F.cosine_similarity(view(candidate),target,dim=1,eps=1e-6)
    return (cost*active).sum()/active.sum().clamp_min(1)
