"""Preserve frozen CLIP evidence outside seen-class text contrasts."""
import torch
from torch.nn.functional import normalize
from src.redraw import ids, peers
from src.redraw_rank import disjoint
from src.interactions import basis


def residual(x,u):
    x=normalize(x.float())
    return normalize(x - (x @ u) @ u.T)


@torch.no_grad()
def targets(z,g,c):
    # Construct all reference averages on CPU so scatter sums are deterministic.
    z=z.detach().cpu()
    avg,valid=peers(z,g)
    other=disjoint(g,c,0)
    # Compare against averages of other drawings of a different photo of the same class.
    assert torch.equal(c[other],c) and (g[other[valid]]!=g[valid]).all()
    return {'self':z, 'same':normalize(avg), 'different':normalize(avg[other])},valid


class Preserve:
    @torch.no_grad()
    def __init__(self,model,resident):
        if resident is None:
            raise ValueError('Preserve needs resident training images')
        ds=resident.dataset
        g,c=ids(ds.all_sketches_path,ds.all_photo_paths)
        def encode(x):
            return normalize(torch.cat([model.clip_model.encode_image(b).float() for b in x.split(256)]))
        u=basis(model.get_student_text_features('sketch'))
        v=basis(model.get_student_text_features('photo'))
        self.u,self.v=u,v
        sk=encode(resident.sk)
        ph=encode(resident.ph)
        self.full=(sk,ph)
        self.photo=residual(ph,v)
        table,valid=targets(residual(sk,u),g,c)
        self.table={k:x.to(sk.device) for k,x in table.items()}
        self.valid=valid.to(sk.device)
        self.stats=dict(paired=int(valid.sum()),sk_rank=u.size(1),ph_rank=v.size(1))
        for k,x in table.items():
            self.stats[k]=float((x[valid]*table['self'][valid]).sum(1).mean())

    def loss(self,features,indices,mode):
        i,j=indices[:2]
        p,q=features[:2]
        if mode=='full':
            a,b=self.full
            q,p=normalize(q.float()),normalize(p.float())
        else:
            a,b=self.table[mode],self.photo
            q,p=residual(q,self.u),residual(p,self.v)
        s=1-(q*a[i]).sum(-1)
        f=1-(p*b[j]).sum(-1)
        return (s*self.valid[i]).mean()+f.mean()
