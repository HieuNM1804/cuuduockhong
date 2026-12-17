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


def transfer_alternatives(student, teacher, labels, cfg, images=None, witness=None):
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
    if witness is not None:
        other, valid = witness
        # Modify only sketch supervision. Keep the random photo's own
        # target and use the original sketch objective for empty sets.
        matched = (ts + remove_true(other)) * .5
        targets[0] = torch.where(valid, matched, targets[0])
    if cfg.get('route'):
        targets = route_targets(teacher, images, labels, cols, cfg)
    return sum(divergence(s,t,cfg.get("tail_kl","sym"))
               for s,t in zip([ss,sp],targets))


@torch.no_grad()
def within_class_targets(teacher, labels, banks, retention):
    """Transfer class confusions across domains, preserving individual evidence.

    The order of the centers is sketch, photo. Each input score
    matrix is in the same seen-class text coordinates as its own bank.
    """
    if not 0 <= retention <= 1:
        raise ValueError('Expected retention in [0,1]')
    mean = [table[labels] for table in banks]
    common = (mean[0] + mean[1]) * .5
    return [common + retention * (t - center) for t, center in zip(teacher, mean)]


def modality(features, cfg, labels=None, grounding=None):
    photo, sketch, tp, ts, _, ss, sp, tts, ttp = features
    if cfg.get("off"):
        return photo.new_zeros((), dtype=torch.float32)
    if any(cfg.get(k) for k in ('margin', 'tail', 'rank', 'columns')):
        if labels is None or cfg.get('base'):
            raise ValueError('Additional distillation requires labels and the configurable branch.')
    witness = None
    if cfg.get('witness') and not (cfg.get('coverage') == 'mass' and cfg.get('rank_stat') == 'ap'
                                   and cfg.get('tail') and not cfg.get('adaptive', True)):
        raise ValueError('Expected AP mass and pooled alternatives')
    terms, students, teachers = [], [], []
    if cfg.get('align'):
        from src.compat import text_cost, reconcile
        costs = text_cost(features)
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
        if name == 'sk' and cfg.get('redraw'):
            target = t.lerp(grounding['redraw'], cfg.get('redraw_mix', .5)) / t_temp
        if method == "cross":
            # Route evidence through the opposite teacher's fixed text basis.
            opposite = T @ unit(other_ta).T
            target = (target + opposite/t_temp)*.5
        if cfg.get('gallery') and name=='sk':
            from src.gallery import gallery_target
            target = gallery_target(target,tx,grounding['gallery'],labels,cfg['gallery'],cfg.get('keep_mass',True))
        if cfg.get('align') and name in cfg.get('branches', ['sk','ph']):
            cost = costs[0 if name=='sk' else 1]
            target = target.lerp(reconcile(s/temp, target, cost), float(cfg['align']))
        weight = None
        if cfg.get('coverage') and name == 'sk':
            from src.coverage import coverage, precision_weight, depth_target
            mode = cfg['coverage']
            mix = cfg.get('depth_mix', .25)
            if mode == 'prefix':
                from src.coverage import ranked_classes, prefix_target
                ranked = ranked_classes(tx, grounding['photo_bank'], 200)
                target = prefix_target(target, labels, ranked, mix, cfg.get('rank_stat', 'ap'))
            else:
                if cfg.get('witness'):
                    from src.witness import witness_target
                    evidence, ap, valid = witness_target(tx, ttp, grounding['photo_bank'], labels,
                                                        cfg.get('tail_temp', .035), cfg['witness'])
                    witness = (evidence, valid)
                    fraction = ap.squeeze(1)
                else:
                    fraction = coverage(tx, labels, grounding['photo_bank'],
                                        statistic=cfg.get('rank_stat', 'precision'))
                if mode == 'mass':
                    target = depth_target(target, labels, fraction, mix,
                                          cfg.get('depth_direction', 'both'))
                else:
                    weight = precision_weight(s/temp, labels, fraction, mode)
        loss = divergence(s/temp, target, cfg.get('kl', 'sym'), weight)
        terms.append(scale*loss)
    result = sum(terms)
    if cfg.get('columns'):
        from src.columns import text_retrieval
        result = result + cfg['columns'] * text_retrieval(students, teachers, labels, cfg)
    if cfg.get('rank'):
        result = result + cfg['rank'] * concept_ranking(students,teachers,labels,cfg)
    if cfg.get('semantic'):
        from src.semantic import semantic_loss
        result = result + cfg['semantic'] * semantic_loss(features, labels, cfg)
    if cfg.get('tail',0):
        if 'within' in cfg:
            teachers = within_class_targets(teachers,labels,grounding['centers'],cfg['within'])
        if 'neighbor_temp' in cfg:
            from src.conditional import neighbors
            teachers = neighbors(teachers,(ts,tp),labels,grounding['banks'],cfg)
        result = result + cfg["tail"]*transfer_alternatives(students,teachers,labels,cfg,(ts,tp),witness)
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

@torch.no_grad()
def route_targets(text, images, labels, cols, cfg):
    """Condition text transfer on teacher retrieval outside the true class."""
    q, g = [unit(x.detach()) for x in images]
    # A shared gallery translation changes all scores in a row by one
    # constant. Subtract before multiplication to make equal keys exact.
    temp = cfg.get('route_temp', .07)
    forward = (q @ (g - g[:1]).T) / temp
    reverse = (g @ (q - q[:1]).T) / temp
    same = labels[:,None] == labels[None,:]
    count = same.sum(0).float()
    def one_way(sim, a, b):
        # Each alternative category receives equal prior regardless of batch count.
        # Center before applying class priors to avoid cancellation at high logits.
        # Subtract probabilities before the matmul. Uniform evidence must cancel.
        centered = sim - sim.amax(-1, keepdim=True)
        prior = (-count.log()).expand_as(sim).masked_fill(same, -torch.inf)
        valid = (~same).any(-1,keepdim=True)
        prior = prior.masked_fill(~valid, 0.)
        delta = (centered + prior).softmax(-1) - prior.softmax(-1)
        residual = (delta * valid) @ b
        base = (a+b)*.5 if cfg.get('pool',True) else a
        return (base + cfg['route'] * residual).gather(1,cols)/cfg.get('tail_temp',.035)
    return one_way(forward,*text), one_way(reverse,*text[::-1])
