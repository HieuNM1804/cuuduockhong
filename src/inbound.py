"""Describe a photo by the seen sketches that put it above the retrieval cut."""
from pathlib import Path
import torch
from torch.nn.functional import normalize, cosine_similarity


def votes(ranked, query_class, nphotos, classes):
    # CPU integer bincount is independent of the order of the sketches.
    index = ranked.long() * classes + query_class.long()[:, None]
    counts = torch.bincount(index.flatten(), minlength=nphotos*classes)
    return counts.reshape(nphotos, classes)


def profile(above, below, prior, kind, smoothing=8.):
    """Relative to the same number of slots just outside each sketch's top k."""
    if kind not in ('boundary','hits','outside','reverse','permute','shift'):
        raise ValueError(kind)
    def average(counts):
        return (counts + smoothing*prior[None]) / (counts.sum(1,keepdim=True)+smoothing)
    if kind == 'hits':
        return average(above) - prior
    if kind == 'outside':
        return average(below) - prior
    delta = average(above)-average(below)
    return -delta if kind == 'reverse' else delta


def within(z,labels):
    # Remove a separate mean for each gallery category without GPU index_add.
    mix = torch.nn.functional.one_hot(labels).float().T
    return z - ((mix @ z) / mix.sum(1,keepdim=True).clamp_min(1))[labels]


def derange(labels):
    shifted = torch.empty_like(labels)
    for label in labels.unique():
        loc = torch.where(labels == label)[0]
        shifted[loc] = loc.roll(max(1,len(loc)//2))
    return shifted


class Inbound:
    @torch.no_grad()
    def __init__(self,resident,bank,modes):
        ds=resident.dataset
        qid=torch.tensor([ds.category_to_label[Path(p).parent.name] for p in ds.all_sketches_path])
        p,labels=bank
        n=len(ds.all_categories)
        idx=torch.cat([(normalize(q.float())@p.T).topk(400).indices.cpu()
                       for q in resident.ts.split(256)])
        a,b=[votes(part,qid,len(p),n).to(p.device).float() for part in idx.split(200,1)]
        self.stats=dict(queries=len(idx),photos=len(p),above=int(a.sum()),below=int(b.sum()),
                        absent=int((a.sum(1)==0).sum()))
        prior=qid.bincount(minlength=n).to(p.device).float()/len(idx)
        self.targets={}
        for mode in sorted(modes):
            target=within(profile(a,b,prior,mode),labels)
            if mode=='permute':
                target=target[derange(labels.cpu()).to(p.device)]
            if mode=='shift':
                target=target.roll(1,1)
            self.targets[mode]=target

    def loss(self,features,indices,mode):
        _,pid,labels=indices
        return contrast_loss(features[0],features[5],self.targets[mode][pid],pid,labels)


def contrast_loss(photos,sketch_text,expected,pid,labels):
    z=normalize(photos.float())@normalize(sketch_text.detach().float()).T
    z=z-z.mean(1,keepdim=True)
    u=z[:,None]-z[None,:]
    v=expected.detach()[:,None]-expected.detach()[None,:]
    mask=(labels[:,None]==labels[None,:])&(pid[:,None]!=pid[None,:])&(v.norm(dim=2)>1.e-6)
    err=1-cosine_similarity(u,v,dim=2,eps=1.e-5)
    return (err*mask).sum()/mask.sum().clamp_min(1)
