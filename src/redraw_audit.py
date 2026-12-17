"""Paired diagnostics from cached Colab rankings. Never imported in training."""
import json
import sys
from pathlib import Path
import torch
from torch.nn.functional import normalize


def transition(b, p, y, names):
    def compare(mask):
        a,v = b[mask],p[mask]
        lost = (a>0) & (v==0)
        return dict(n=len(a), gained=int((a<v).sum()), dropped=int((a>v).sum()),
                    recovered=int(((a==0)&(v>0)).sum()), lost=int(lost.sum()),
                    lost_from_le_5_hits=int((lost & (a<=.025)).sum()),
                    big_gain=int(((a<.2)&(v>=.8)).sum()), big_loss=int(((a>=.8)&(v<.2)).sum()),
                    delta_P=float(100*(v-a).mean()), delta_hits=round(float((v-a).sum())*200))
    return dict(all=compare(y>=0), classes={k:compare(y==i) for i,k in enumerate(names)})


@torch.no_grad()
def audit(root):
    def load(path):
        return torch.load(root/path, weights_only=True, map_location='cpu', mmap=True)
    _,y,_,z = load('val.pt')
    assert len(y)==12694 and len(z)==12552
    scores, vectors, runs = {}, {}, {}
    for study in ['kd_32change','kd_32low','kd_32direct']:
        meta=json.loads((root/study/'scores.json').read_bytes())
        names=meta['classes']
        for k,run in meta['runs'].items():
            q,g,idx,_,p=load(study+'_'+k+'.pt')
            assert idx.shape==(len(y),200)
            hit=z[idx]==y[:,None]
            torch.testing.assert_close(p,hit.float().mean(1))
            assert abs(float(p.mean())-run['repo_p'])<.0003
            scores[k]=p
            vectors[k]=[normalize(x.float().cuda()) for x in (q,g)]
            runs[k]=dict(p=float(p.mean()),zero=int((p==0).sum()), replay_zero=run['zero'],
                         early=int((hit[:,0] & (p<.5)).sum()),sha256=run['sha256'])
    base='changebase2'
    for k,v in runs.items():
        v['vs_base']=transition(scores[base],scores[k],y,names)
        for tag,(query,photo) in [('sketch',(k,base)),('photo',(base,k))]:
            idx=torch.cat([(x @ vectors[photo][1].T).topk(200).indices.cpu() for x in vectors[query][0].split(512)])
            v[tag+'_only_P']=float(z[idx].eq(y[:,None]).float().mean())
    return dict(reference=base,runs=runs,queries=len(y))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
