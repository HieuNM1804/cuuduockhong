"""Compare ranked lists for the same held-out sketches. No training code uses this output."""
import json
from pathlib import Path
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def audit(w):
    def load(path):
        return torch.load(w / path, weights_only=True, map_location='cpu', mmap=True)
    _, y, _, z = load('val.pt')
    names = json.loads((w / 'kd_32two/metrics.json').read_text())['classes']
    assert y.shape == (12694,) and z.shape == (12552,)
    states = {'teacher':'teacher', 'ident3':'kd_ident32_ident3',
              'twopool2':'kd_32two_twopool2', 'two2':'kd_32two_two2',
              'colkd2':'kd_32columns_colkd2',
              'depthmass2':'kd_32depth_depthmass2',
              'masslarge2':'kd_32fraction_masslarge2'}
    stats = {}
    missing = []
    for tag, file in states.items():
        if not (w / (file+'.pt')).exists():
            missing.append(tag)
            continue
        q, g = load(file + '.pt')[:2]
        assert q.size(0) == y.numel() and g.size(0) == z.numel()
        g = normalize(g.cuda().float())
        ids = torch.cat([(normalize(x.cuda().float()) @ g.T).topk(200).indices.cpu()
                         for x in q.split(512)])
        hits = z[ids].eq(y[:, None])
        p = hits.float().mean(1)
        first = torch.where(hits.any(1), hits.long().argmax(1)+1, 201)
        stats[tag] = p, first, ids
    report = {'missing': missing, 'queries': len(y), 'runs': {}}
    t, tf, _ = stats['teacher']
    for tag, (p, first, ids) in stats.items():
        def group(mask):
            recover = mask & (t >= .8) & (p < .2)
            dominant = z[ids[recover]].flatten().bincount(minlength=len(names))
            return dict(n=int(mask.sum()), p=p[mask].mean().item(),
                        teacher_p=t[mask].mean().item(), zero=int((mask & (p == 0)).sum()),
                        gap_sum=float((t-p)[mask].sum()), missed=int(recover.sum()),
                        flipped=int((mask & (p >= .8) & (t < .2)).sum()),
                        early=int((mask & (first == 1) & (p < .5)).sum()),
                        late=int((mask & (first > 20) & (tf == 1)).sum()),
                        most_retrieved={names[j]: int(dominant[j]) for j in dominant.topk(3).indices if dominant[j]})
        report['runs'][tag] = {'all': group(y>=0), 'classes': {k:group(y==i) for i,k in enumerate(names)}}
    if 'depthmass2' in stats:
        base = stats['depthmass2'][0]
        for tag, (values, _, _) in stats.items():
            delta = values - base
            report['runs'][tag]['vs_depthmass2'] = dict(
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                rescued=int(((values > 0) & (base == 0)).sum()),
                lost=int(((values == 0) & (base > 0)).sum()),
                by_class={k:float(delta[y == i].mean()) for i,k in enumerate(names)})
    return report
