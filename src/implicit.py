"""Learn pairwise evidence in a class vocabulary with the answers withheld."""
import torch
from torch.nn.functional import normalize, cosine_similarity
from src.duel import choices


def background(labels, n, mode):
    ids=torch.arange(n,device=labels.device)
    hide=labels[:,None]==ids
    keep=~(hide[:,None,:]|hide[None,:,:])
    if mode=='full':
        return torch.ones_like(keep)
    if mode=='placebo':
        return keep.roll(max(1,n//2),2)
    return keep


def evidence(q,p,mask):
    # Covariance contributions of each remaining name under the two possible matches.
    count=mask.sum(-1,keepdim=True).clamp_min(1)
    def contrast(z):
        d=(z[:,None,:]-z[None,:,:])*mask
        return d-mask*(d.sum(-1,keepdim=True)/count)
    return contrast(q)*contrast(p)


def loss(features,labels,cfg):
    p,q,tp,tq,_,qs,ps,qt,pt=features
    def project(z,u):
        return normalize(z.float())@normalize(u.detach().float()).T
    mode=cfg['implicit']
    mask=background(labels,ps.size(0),mode)
    with torch.no_grad():
        rivals=choices(features,labels,'uniform' if mode=='uniform' else 'hard',8)
        target=evidence(project(tq,qt),project(tp,pt),mask)
        if mode=='shuffle':
            target=evidence(project(tq,qt).roll(1,1),project(tp,pt).roll(1,1),mask)
    a,b=project(q,qs),project(p,ps)
    def metric(x,y):
        cost=1-cosine_similarity(evidence(x,y,mask),target,dim=-1,eps=1e-8)
        return (cost*rivals).sum()/rivals.sum().clamp_min(1)
    return metric(a,b.detach())+cfg['photo_ratio']*metric(a.detach(),b)
