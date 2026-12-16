"""Per-query development diagnostics from frozen ViT-B/32, prompted and teacher features."""
from pathlib import Path
import torch
from torch.nn.functional import normalize
import json
from src.model import _load_clip_model

@torch.no_grad()
def diagnose(work):
    sketch, y, photo, z = torch.load(work/'val.pt',map_location='cuda',weights_only=True)
    b = _load_clip_model('ViT-B/32').cuda().eval()
    def encode(x):
        return torch.cat([b.encode_image(t) for t in x.split(512)])
    def p200(q, g):
        sim = normalize(q.float()) @ normalize(g.float()).T
        return (z[sim.topk(200).indices] == y[:,None]).float().mean(1)
    raw = (encode(sketch),encode(photo))
    score = {'frozen':p200(*raw)}
    for name, file in [('teacher','teacher.pt'), ('control','kd_32match_alt2.pt'), ('pool','kd_32paper_pool3.pt'), ('rank','kd_32rank_rank2.pt'), ('shift','kd_32view_shift2.pt'), ('mirror','kd_32view_mirror2.pt')]:
        q,g = torch.load(work/file,map_location='cuda',weights_only=True)[:2]
        score[name] = p200(q,g)
        if name == 'pool':
            score['frozen_query'] = p200(raw[0],g)
            score['frozen_gallery'] = p200(q,raw[1])
    names=json.loads((work/'kd_32paper/metrics.json').read_text())['classes']
    summary={}
    for key, p in score.items():
        miss = p<.2
        def diff(v):
            a = p-v
            return dict(gain=float(a.mean()),improve=int((a>.1).sum()),worse=int((a<-.1).sum()),lost=int((miss&(v>=.8)).sum()),recovered=int(((p>=.8)&(v<.2)).sum()))
        summary[key]=dict(p=float(p.mean()),zero=int((p==0).sum()),low=int(miss.sum()),per_class={name:float(p[y==i].mean()) for i,name in enumerate(names)},vs={k:diff(v) for k,v in score.items() if k!=key})
    return summary

if __name__=='__main__':
    import sys
    w=Path(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(diagnose(w),indent=2))
