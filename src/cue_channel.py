"""Learn how evidence in a photograph is expressed in real drawings."""
from pathlib import Path
import torch
from torch.nn import functional as F
from src.redraw import ids
from src.redraw_rank import disjoint


def probes(bank):
    return F.normalize(bank.float().mean(1),dim=-1)


def project(x, u):
    return F.normalize(x.float(),dim=1) @ u.T


def standardize(z, sample):
    return (z-sample.mean(0))/sample.std(0,correction=0).clamp_min(1e-6)


def states(z, smooth=False):
    # The middle bin records weak evidence for both ends of a contrast.
    if smooth:
        neg,pos = torch.sigmoid(4*(-z-.65)),torch.sigmoid(4*(z-.65))
        return torch.stack((neg,1-neg-pos,pos),dim=2)
    code = (z >= -.65).long() + (z > .65).long()
    return F.one_hot(code,3).float()


def estimate(q, p, control, alpha=2.):
    # Both pairings have exactly the same sketch and photo marginals.
    def counts(b):
        return torch.einsum('nki,nkj->kij',q,b) + alpha
    return counts(p).log() - counts(control).log()


def paired(q,p,h):
    return torch.einsum('bki,kij,bkj->bk',q,h,p)


def scores(q,p,h):
    # h is indexed by sketch class fold, then by shape axis.
    return torch.einsum('akj,bkj->akb',torch.einsum('aki,akij->akj',q,h),p)


def table_variant(h,mode):
    if mode in ('symmetric','permsym'):
        return (h+h.mT)*.5
    if mode=='reverse':
        return h.mT
    if mode=='omit':
        # Set the contribution of weak sketch evidence to zero.
        out=h.clone()
        out[...,1,:]=0
        return out
    if mode=='linear':
        z=h.new_tensor([-1.,0.,1.])
        return (z[:,None]*z[None,:]).expand_as(h)
    if mode in ('matched','shuffle'):
        return h
    raise ValueError(mode)


def accuracy(x):
    return ((x>0).float()+.5*(x==0).float()).mean().item()


class CueChannel:
    @torch.no_grad()
    def __init__(self, resident, banks):
        ds = resident.dataset
        paths = [Path(x) for x in ds.all_sketches_path]
        photos = [Path(x) for x in ds.all_photo_paths]
        lookup = {(p.parent.name,p.stem): i for i,p in enumerate(photos)}
        groups,c = ids(paths, photos)
        paired_id = torch.tensor([lookup.get((p.parent.name,p.stem.rpartition('-')[0]),-1)
                                  for p in paths])
        other = disjoint(groups,c,0)
        ok = (other != torch.arange(len(c))) & (paired_id >= 0)
        if not torch.equal(ok,ok[other]) or not (paired_id[ok] != paired_id[other[ok]]).all():
            raise ValueError('Incomplete source photograph mapping')
        device = resident.ts.device
        self.student = probes(banks[0])
        uq,up = probes(banks[1])
        q,p = project(resident.ts,uq), project(resident.tp,up)
        self.fold = (c % 4).to(device)
        self.q = torch.empty_like(q)
        hlist,plist,diag = [],[],{}
        ok,paired_id,other = (x.to(device) for x in (ok,paired_id,other))
        for fold in range(4):
            test = self.fold == fold
            fit,valid = ~test & ok, test & ok
            # The table and both thresholds exclude all classes in this fold.
            zq = standardize(q,q[fit])
            zp = standardize(p,p[paired_id[fit]])
            self.q[test] = zq[test]
            plist.append(zp)
            qs = states(zq)
            ps = states(zp)[paired_id.clamp_min(0)]
            h = estimate(qs[fit], ps[fit], ps[other[fit]])
            hlist.append(h)
            diff = ps[valid] - ps[other[valid]]
            for kind in ('matched','symmetric','reverse','omit','linear'):
                delta = paired(qs[valid],diff,table_variant(h,kind)).sum(1)
                diag.setdefault(kind,[]).append(accuracy(delta))
            a,b = (F.normalize(resident.tp[paired_id[i]].float()) for i in (valid,other[valid]))
            diag.setdefault('cosine',[]).append(accuracy(((a-b)*resident.ts[valid].float()).sum(1)))
        self.p = torch.stack(plist)
        self.h = torch.stack(hlist)
        self.stats = dict(eligible=int(ok.sum()),fold_acc=diag)

    def loss(self, features, indices, cfg):
        qid,pid = indices[:2]
        mode = cfg['cue']
        h = table_variant(self.h, mode)
        fold = self.fold[qid]
        # Compute all four gallery encodings, using query-specific thresholds.
        # All in-batch photos are considered at the same time.
        q = states(self.q[qid])
        ps = torch.stack([states(p[pid]) for p in self.p])
        readout = torch.einsum('aki,akij->akj',q,h[fold])
        ref = torch.einsum('akj,abkj->akb',readout,ps[fold])
        if mode in ('shuffle','permsym'):
            ref = ref.roll(1,2)
        # Eliminate constant offsets that cannot change a query's ranking.
        def center(a):
            return (a-a.mean(-1,keepdim=True)).flatten(1)
        def soft(z,axis):
            y = project(z,axis)
            return states(standardize(y,y),True)
        photo,sketch = features[:2]
        x = soft(sketch,self.student[0])
        y = soft(photo,self.student[1])
        mode = cfg.get('duel')
        if mode:
            from src.duel import align, choices
            mask = choices(features, indices[2], mode, cfg.get('rivals',8))
        target = center(ref)
        def distance(a,b):
            raw = scores(a,b,h[fold])
            if mode:
                return align(raw,ref,mask,mode)
            pred = center(raw)
            return 1-F.cosine_similarity(pred,target,dim=1).mean()
        return distance(x,y.detach())+cfg['photo_ratio']*distance(x.detach(),y)
