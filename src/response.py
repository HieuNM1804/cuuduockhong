"""Estimate a gallery-to-text response from repeated drawings on the seen split."""
import torch
from torch.nn.functional import normalize, cosine_similarity
from src.redraw import ids
from src.redraw_rank import partners, disjoint


def center(z):
    return z - z.mean(dim=0,keepdim=True)


@torch.no_grad()
def moment(z,t,g,c,kind):
    z=normalize(z.detach().float())
    t=center(normalize(t.detach().float()))
    if kind=='identity':
        return t
    if kind not in ('paired','different','shuffle','shrink'):
        raise ValueError(kind)
    j=disjoint(g,c,0) if kind=='different' else partners(g,0)
    valid=j!=torch.arange(len(j))
    if not valid.any():
        raise ValueError('Need repeated drawings')
    d=(z[valid.to(z.device)]-z[j[valid].to(z.device)])
    logits=d@t.T
    if kind=='shuffle':
        rng=torch.Generator().manual_seed(71)
        logits=logits[torch.randperm(len(logits),generator=rng).to(d.device)]
    m=(logits.T@d)/len(d)
    if kind=='shrink':
        # Add the component predicted under isotropic sketch variation.
        m=m+t*d.square().sum(1).mean()/d.size(1)
    return m


def response_loss(photo,text,tp,table):
    # Center over photos. A fixed score offset cannot distinguish gallery items.
    q=center(normalize(photo.float()))@center(normalize(text.detach().float())).T
    target=center(normalize(tp.detach().float()))@table.detach().T
    return 1-cosine_similarity(q,target,dim=1,eps=1e-7).mean()


@torch.no_grad()
def build(resident,text,modes):
    ds=resident.dataset
    g,c=ids(ds.all_sketches_path,ds.all_photo_paths)
    tables={key:moment(resident.ts,text,g,c,key) for key in sorted(modes)}
    anchor=tables['paired'] if 'paired' in tables else moment(resident.ts,text,g,c,'paired')
    stats={k:dict(norm=float(v.norm()),cosine=float(cosine_similarity(
        anchor.flatten(),v.flatten(),dim=0))) for k,v in tables.items()}
    stats['eligible']=int((g.bincount()[g]>1).sum())
    return tables,stats
