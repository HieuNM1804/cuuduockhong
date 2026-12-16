from pathlib import Path
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def analyze(w):
    def load(key):
        return torch.load(w/(key+'.pt'),map_location='cpu',mmap=True,weights_only=True)
    _, y, _, z = load('val')
    y,z = y.cuda(),z.cuda()
    files = {'ident3':'kd_ident32', 'two2':'kd_32two', 'twopool2':'kd_32two',
             'colkd2':'kd_32columns','meanres2':'kd_32within','tiedall2':'kd_32tied',
             'feedend2':'kd_32feedback','once3':'kd_32route','fourpool3':'kd_32four'}
    vectors = {}
    for k,run in files.items():
        if (w/(run+'_'+k+'.pt')).exists():
            vectors[k] = [normalize(v.cuda().float()) for v in load(run+'_'+k)[:2]]
    assert {'ident3','twopool2','two2','colkd2'} <= vectors.keys()
    score, misses, swaps = {}, {}, {}
    for a,(q,_) in vectors.items():
        swaps[a]={}
        for b,(_,g) in vectors.items():
            top = torch.cat([(part @ g.T).topk(200).indices for part in q.split(1024)])
            p = (z[top] == y[:,None]).float().mean(1)
            swaps[a][b] = p.mean().item()
            if a == b:
                score[a] = p
    for a,v in score.items():
        misses[a]={}
        for b,u in score.items():
            misses[a][b] = dict(both=int(((v<.2)&(u<.2)).sum()),
                                 recover=int(((v<.2)&(u>=.8)).sum()),
                                 mean_abs=float((v-u).abs().mean()))
    return dict(precision=swaps, differences=misses, queries=len(y))
