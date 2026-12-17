"""Predict a change of teacher ranking using text evidence across two drawings."""
import torch
from torch.nn.functional import normalize, cosine_similarity
from src.redraw import ids, shuffled_groups
from src.geometry import PAIRS

PARTS = ('a handle', 'two handles', 'a tail', 'a pair of wings', 'a long neck',
         'a mouth', 'two ears', 'four legs', 'a wheel', 'a row of teeth',
         'a pointed tip', 'a hollow center', 'a row of windows', 'a blade',
         'a flat base', 'a head', 'a trunk', 'a slender stem', 'a pair of eyes',
         'an outer frame', 'a roof', 'a pair of fins', 'a horn', 'a joint')


def partners(groups, step):
    """Cycle through distinct peers. Singleton rows pair with themselves."""
    if step < 0:
        raise ValueError('Use a nonnegative epoch')
    order = groups.argsort(stable=True)
    size = groups.bincount()
    start = (size.cumsum(0)-size)[groups]
    n = size[groups]
    offset = 1 + step % (n-1).clamp_min(1)
    return order[start + (order.argsort()-start+offset) % n]


def disjoint(groups, labels, step):
    """Permute eligible rows within class, excluding every same-reference pair."""
    if step < 0:
        raise ValueError('Use a nonnegative epoch')
    active = groups.bincount()[groups] > 1
    index = torch.arange(len(groups))
    rng = torch.Generator().manual_seed(777 + step)
    for c in labels.unique():
        ids = ((labels == c) & active).nonzero().flatten()
        if not len(ids):
            continue
        _, g, counts = groups[ids].unique(return_inverse=True, return_counts=True)
        if 2 * int(counts.max()) > len(ids):
            raise ValueError('Insufficient distinct references for a permutation')
        order = torch.randperm(len(counts), generator=rng)[g]
        perm = torch.randperm(len(ids), generator=rng)
        rows = ids[perm[order[perm].argsort(stable=True)]]
        index[rows] = rows.roll(len(ids)//2)
    assert torch.equal(index.sort().values,torch.arange(len(groups)))
    assert (groups[active] != groups[index[active]]).all()
    assert torch.equal(labels,labels[index])
    return index


def pairs(ds):
    g, c = ids(ds.all_sketches_path, ds.all_photo_paths)
    shuffle = shuffled_groups(g, c)
    stats = {}
    for tag, grp in [('same',g), ('shuffled',shuffle)]:
        other = partners(grp,0)
        assert torch.equal(c,c[other])
        valid = other != torch.arange(len(g))
        stats[tag] = dict(valid=int(valid.sum()), same_photo=int(((g==g[other]) & valid).sum()))
    if stats['same']['valid'] < len(g)//2:
        raise ValueError('Insufficient verified pairs')
    return dict(same=g, shuffled=shuffle, labels=c), stats


def axes(x):
    # Symmetric orthogonalization keeps the sign and ordering of the prompts.
    x = normalize(x.float())
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    if s.min().item() < 1e-5 or x.size(0) > x.size(1):
        raise ValueError('Dependent text directions')
    return u @ v


@torch.no_grad()
def dictionary(model):
    from clip import clip
    pairs = [('with a '+a+' shape', 'with a '+b+' shape') for a,b in
             (x.split('|') for x in PAIRS)]
    pairs.extend(('with '+name, 'without '+name) for name in PARTS)
    prompts = [f'a {view} of an object {desc}.' for view in ('sketch','photo')
               for pair in pairs for desc in pair]
    z = normalize(model.clip_model.encode_text(clip.tokenize(prompts).cuda()).float())
    a,b = z.view(2,len(pairs),2,-1).unbind(2)
    text = axes((a-b).mean(0))
    rand = torch.randn(text.shape, generator=torch.Generator().manual_seed(42))
    return {'text':text, 'random':axes(rand).to(text.device)}


def changes(a,b,g,frame=None,roll=False):
    d = normalize(a.float()) - normalize(b.float())
    g = normalize(g.float())
    if frame is not None:
        d,g = d @ frame.T, g @ frame.T
        if roll:
            g = g.roll(1,1)
    score = d @ g.T
    return score - score.mean(-1,keepdim=True)


def match(a,b,g,ta,tb,tg,frame=None,roll=False):
    target = changes(ta.detach(),tb.detach(),tg.detach())
    pred = changes(a,b,g,frame,roll)
    valid = target.norm(dim=-1).gt(1e-6)
    error = 1 - cosine_similarity(pred,target,dim=-1,eps=1e-6)
    return (error * valid).sum() / valid.sum().clamp_min(1)


def directed(a,b,g,ta,tb,tg,frames,cfg):
    mode = cfg['redraw_rank']
    if mode not in ('text','raw','roll','random'):
        raise ValueError(mode)
    frame = None if mode=='raw' else frames['random' if mode=='random' else 'text']
    branch = cfg.get('redraw_branch','both')
    if branch == 'both':
        return match(a,b,g,ta,tb,tg,frame,mode=='roll')
    if branch == 'photo':
        return match(a.detach(),b.detach(),g,ta,tb,tg,frame,mode=='roll')
    if branch == 'sketch':
        return match(a,b,g.detach(),ta,tb,tg,frame,mode=='roll')
    if branch == 'split':
        if mode != 'text' and cfg.get('photo_basis') != mode:
            raise ValueError('Use a matching sketch and photo basis for controls')
        sketch = match(a,b,g.detach(),ta,tb,tg,frame,mode=='roll')
        other = cfg.get('photo_basis','random')
        if other not in ('text','raw','random','roll'):
            raise ValueError(other)
        gallery = None if other == 'raw' else frames['text' if other=='roll' else other]
        photo = match(a.detach(),b.detach(),g,ta,tb,tg,gallery,other=='roll')
        return sketch + cfg.get('photo_ratio',1.) * photo
    raise ValueError(branch)


def redraw_loss(model,features,resident,idx,frames,cfg,transfer=None):
    p,q,tp,tq = features[:4]
    with torch.set_grad_enabled(cfg.get('redraw_branch')!='photo'):
        other = model.encode_student_image(resident.sk.index_select(0,idx),'sketch')
    target = resident.ts.index_select(0,idx)
    if cfg.get('order_switch'):
        from src.order_switch import switch_loss
        return switch_loss(q,other,p,tq,target,tp,frames,cfg)
    if transfer is not None:
        return transfer(q,other,p,tq,target,tp,cfg['photo_ratio'])
    return directed(q,other,p,tq,target,tp,frames,cfg)


def fade(epoch, step, steps):
    """Use the complete auxiliary loss in epoch one and fade to zero in epoch two."""
    if min(epoch, step) < 0 or steps < 2 or step >= steps:
        raise ValueError('Invalid epoch, step or epoch size')
    if epoch == 0:
        return 1.
    if epoch == 1:
        return 1. - step / (steps - 1)
    return 0.
