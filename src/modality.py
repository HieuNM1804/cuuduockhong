"""Seen-only image/text distillation. No inference-time text or extra parameters."""
import torch
from torch.nn import functional as F
from src.losses import image_text_kd_loss


def unit(x):
    return F.normalize(x.float(), dim=-1)


def divergence(student, target, kind="sym", weights=None):
    s = F.log_softmax(student.float(), -1)
    t = F.log_softmax(target.detach().float(), -1)
    forward = (t.exp() * (t - s)).sum(-1)
    backward = (s.exp() * (s - t)).sum(-1)
    values = {"sym": (forward+backward)*.5, "forward": forward, "reverse": backward}[kind]
    if weights is not None:
        values = values * weights.detach()
    return values.mean()


def transfer_alternatives(student, teacher, labels, cfg):
    """Leave the seen class out; estimate transferable alternatives using both views.

    Row i is paired by CATEGORY, not by instance. The two input lists contain
    [sketch->sketch text, photo->photo text] cosine matrices over seen classes.
    """
    temp = cfg.get("tail_temp", .035)
    n = student[0].size(1)
    if n < 2 or temp <= 0:
        raise ValueError('Alternative distillation needs two classes and a positive temperature.')
    # Gather, do not multiply a zero probability by -inf in the reverse KL.
    cols = torch.arange(n-1, device=labels.device)[None]
    cols = cols + (cols >= labels[:, None]).long()
    def remove_true(scores):
        return scores.gather(1, cols)

    ts, tp = [remove_true(t.detach())/temp for t in teacher]
    ss, sp = [remove_true(s)/temp for s in student]
    # Shared confusions are useful only where the two distributions overlap.
    gate = ((ts.log_softmax(-1)+tp.log_softmax(-1))*.5).exp().sum(-1, keepdim=True)
    strength = cfg.get("cross_weight", 1.) * (gate if cfg.get("adaptive", True) else 1.)
    pooled = (ts+tp)*.5
    targets = [t.lerp(pooled,strength) for t in (ts,tp)]
    return sum(divergence(s,t,cfg.get("tail_kl","sym"))
               for s,t in zip([ss,sp],targets))


def modality(features, cfg, labels=None, grounding=None):
    photo, sketch, tp, ts, _, ss, sp, tts, ttp = features
    if cfg.get("off"):
        return photo.new_zeros((), dtype=torch.float32)
    if cfg.get('margin') or cfg.get('tail') or cfg.get('rank'):
        if labels is None or cfg.get('base'):
            raise ValueError('Additional distillation requires labels and the configurable branch.')
    terms, students, teachers = [], [], []
    for name, x, tx, a, ta, other_a, other_ta, temp in (
        ("sk", sketch, ts, ss, tts, sp, ttp, .02),
        ("ph", photo, tp, sp, ttp, ss, tts, .15),
    ):
        scale = cfg.get(name+"_w", 1.)
        temp = cfg.get(name, temp)
        if cfg.get("base"):
            terms.append(image_text_kd_loss(x, a, tx, ta, temp))
            continue
        S, T = unit(x), unit(tx.detach())
        A, B = unit(a), unit(ta)
        mix = cfg.get("mix", 0.)
        sa = unit((1-mix)*A + mix*unit(other_a))
        tb = unit((1-mix)*B + mix*unit(other_ta))
        if cfg.get('ground'):
            opposite = 'ph' if name == 'sk' else 'sk'
            vs, vt = grounding[opposite if cfg.get('opposite', True) else name]
            sa = grounded_text(sa, vs, cfg['ground'])
            tb = grounded_text(tb, vt, cfg['ground'])
        s, t = S @ sa.T, T @ tb.T
        students.append(s)
        teachers.append(t)
        method = cfg.get("method", "kl")
        if method == "standard":
            s = s / s.std(-1,keepdim=True).clamp_min(1e-5)
            t = t / t.std(-1,keepdim=True).clamp_min(1e-5)
        t_temp = cfg.get(name+"_t",temp)
        target = t/t_temp
        if method == "cross":
            # Route evidence through the opposite teacher's fixed text basis.
            opposite = T @ unit(other_ta).T
            target = (target + opposite/t_temp)*.5
        loss = divergence(s/temp, target, cfg.get("kl","sym"))
        terms.append(scale*loss)
    result = sum(terms)
    if cfg.get('rank'):
        result = result + cfg['rank'] * concept_ranking(students,teachers,labels,cfg)
    if cfg.get('semantic'):
        from src.semantic import semantic_loss
        result = result + cfg['semantic'] * semantic_loss(features, labels, cfg)
    if cfg.get('tail',0):
        result = result + cfg["tail"]*transfer_alternatives(students,teachers,labels,cfg)
    if cfg.get('margin', 0):
        result = result + cfg['margin'] * sum(
            margin_transfer(s,t,labels,cfg) for s,t in zip(students,teachers))
    return result


def margin_transfer(s, t, labels, cfg):
    """One-sided pairwise supervision from a reliable teacher on seen text.

    Only repair gaps that fall short of the teacher. The detached student
    selects difficult competitors. No instance matching across modalities.
    """
    y = labels[:, None]
    with torch.no_grad():
        t = t.detach().float()
        candidates = s.detach().scatter(1, y, -torch.inf).topk(
            min(cfg.get('competitors', 8), s.shape[1]-1), dim=1).indices
        advantage = t.gather(1, y) - t.gather(1, candidates)
        confidence = torch.sigmoid(advantage / .02)
        desired = advantage.clamp(0., cfg.get('cap', .10))
    gap = s.gather(1, y) - s.gather(1, candidates)
    return (confidence * F.relu((desired-gap)/.04).square()).mean()

@torch.no_grad()
def build_grounding(model, pairs):
    """Frozen seen-class visual directions, built from epoch one, without prompts."""
    images_p, images_s, tp, ts, labels = pairs
    labels = labels.flatten().long()
    classes = len(model.classnames)
    counts = torch.bincount(labels, minlength=classes)
    if len(counts) != classes or not counts.all():
        raise ValueError('Incomplete training class coverage')

    def pool(x):
        # Group via a small one-hot matrix for deterministic CUDA reduction.
        return assignment @ unit(x) / counts[:, None]

    assignment = F.one_hot(labels, classes).float().T.contiguous()
    def visual(x):
        return torch.cat([model.clip_model.encode_image(b) for b in x.flatten(0, 1).split(512)])

    return {name: (pool(visual(images)), pool(teacher.flatten(0, 1)))
            for name, images, teacher in [('ph', images_p, tp), ('sk', images_s, ts)]}


def grounded_text(text, visual, strength):
    """Rotate category directions while retaining the common text component."""
    t = unit(text.detach())
    center = t.mean(0, keepdim=True)
    delta = t - center
    v = unit(visual.detach() - visual.detach().mean(0, keepdim=True))
    return unit(center + delta.norm(dim=1, keepdim=True) * unit(unit(delta).lerp(v, strength)))

def concept_ranking(student, teacher, labels, cfg):
    """Transfer a text concept's ranking of images, conditional on other classes.

    A class that is absent from the batch is still a valid query. Removing all
    literal matches prevents a single highly recognizable positive from dominating
    the distribution of visually related examples. Keep the two domains separate.
    """
    temp = cfg.get('rank_temp', .025)
    if temp <= 0:
        raise ValueError('rank_temp must be positive')
    cols = torch.arange(student[0].size(1), device=labels.device)[:, None]
    omit = cols == labels[None, :]
    def logits(x):
        return (x.float().T / temp).masked_fill(omit, -1e4)
    return sum(divergence(logits(x), logits(y)) for x, y in zip(student, teacher))


def sketch_view(sketch, view):
    """A second training view. Use the white canvas as the padding value."""
    if view == 'identity':
        return sketch
    if view == 'mirror':
        return sketch.flip(-1)
    if view in ('orbit', 'scale'):
        b,c,h,w = sketch.shape
        # Reflect, translate up to half a patch, optionally vary ink scale.
        reflection = torch.randint(0,2,(b,1,1),device=sketch.device)*2-1
        if view == 'orbit':
            flip = torch.where((reflection>0)[:,None],sketch,sketch.flip(-1))
            return sketch_view(flip, 'shift')
        size = torch.empty(b,1,1,device=sketch.device).uniform_(.8,1.1)
        dx,dy = torch.empty(2,b,1,1,device=sketch.device).uniform_(-16,16)
        y = (torch.arange(h,device=sketch.device)[None,:,None]-(h-1)/2+dy) / size
        x = reflection*(torch.arange(w,device=sketch.device)[None,None,:]-(w-1)/2+dx) / size
        grid = torch.stack(torch.broadcast_tensors(2*x/w,2*y/h),dim=-1)
        white = sketch.amax((-2,-1),keepdim=True)
        return (F.grid_sample((sketch-white).float(),grid,align_corners=False)+white).to(sketch)
    if view != 'shift':
        raise ValueError('Unknown training view')
    b, _, h, w = sketch.shape
    # ViT-B/32 has non-overlapping patches. Vary the phase within one patch.
    tx, ty = torch.randint(-16,16,(2,b,1,1),device=sketch.device)
    y = torch.arange(h,device=sketch.device)[None,:,None] + ty
    x = torch.arange(w,device=sketch.device)[None,None,:] + tx
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    addr = (y.clamp(0,h-1)*w + x.clamp(0,w-1)).flatten(1)
    shifted = sketch.flatten(2).gather(2,addr[:,None].expand(-1,3,-1)).view_as(sketch)
    return torch.where(valid[:,None],shifted,sketch.amax((-2,-1),keepdim=True))


def view_loss(alt, features, labels, cfg):
    """Transfer clean teacher semantics to a transformed student sketch."""
    _, _, tp, ts, _, ss, _, tts, ttp = features
    s = unit(alt) @ unit(ss.detach()).T
    t = unit(ts.detach()) @ unit(tts.detach()).T
    if cfg.get('view_target') == 'alternatives':
        p = unit(tp.detach()) @ unit(ttp.detach()).T
        cols = torch.arange(t.size(1)-1, device=s.device)[None]
        cols = cols + (cols >= labels[:,None]).long()
        temp = cfg.get('tail_temp', .035)
        return divergence(s.gather(1,cols)/temp, ((t+p)*.5).gather(1,cols)/temp)
    return divergence(s/cfg.get('sk',.02),t/cfg.get('sk_t',.02))
