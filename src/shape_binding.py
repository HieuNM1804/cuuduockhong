"""Transfer class-dependent shape evidence for individual gallery choices."""
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from src.geometry import PAIRS


@torch.no_grad()
def bank(work, model, dataset):
    import open_clip
    from clip import clip
    classes = sorted({Path(s).parent.name for s in dataset.all_sketches_path})
    if len(classes) != 104:
        raise ValueError('Use Sketchy split 2 training categories only')
    texts = [f'a {domain} of the {c.replace("_", " ")} with a {a} shape.'
             for domain in ('sketch', 'photo') for c in classes
             for pair in PAIRS for a in pair.split('|')]
    digest = hashlib.sha256(str(texts).encode()).hexdigest()
    path = work / ('binding_b32_dfn5b_' + digest[:16] + '.pt')
    if not path.exists():
        def run(encoder, tokenizer):
            chunks = []
            for i in range(0, len(texts), 256):
                x = tokenizer(texts[i:i+256]).cuda()
                chunks.append(F.normalize(encoder.encode_text(x).float()))
            l, r = torch.cat(chunks).view(2, len(classes), len(PAIRS), 2, -1).unbind(3)
            return l - r
        student = run(model.clip_model, clip.tokenize)
        name = 'ViT-H-14-quickgelu'
        teacher = open_clip.create_model(name, pretrained='dfn5b', precision='fp16', device='cuda').eval()
        ref = run(teacher, open_clip.get_tokenizer(name))
        torch.save((student, ref), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    banks = torch.load(path, map_location='cuda', weights_only=True)
    if any(t.shape != (2, 104, len(PAIRS), d) or not t.isfinite().all()
           for t,d in zip(banks, (512,1024))) or len(banks) != 2:
        raise ValueError('Invalid frozen text bank')
    return banks, digest


def responses(x, contrasts, mode):
    # Remove main effects in the score domain. Each feature uses all classes.
    z = (F.normalize(x.float()) @ contrasts.flatten(0,1).T).view(len(x), *contrasts.shape[:2])
    z = z - z.mean(0, keepdim=True)
    if mode == 'generic':
        return z.mean(1, keepdim=True)
    if mode == 'whole':
        return z
    return z - z.mean(1, keepdim=True)


def evidence(q, p):
    # For each shape distinction, correlate its noun-dependent response
    # between a query and each gallery image. Keep the shape axis intact.
    return torch.bmm(q.permute(2,0,1),p.permute(2,1,0)).permute(1,0,2)


def loss(features, banks, cfg):
    mode = cfg['binding']
    if mode not in ('matched','generic','whole','concept','photo','noun'):
        raise ValueError(mode)
    p, q, tp, tq = features[:4]
    (sq,sp), (tqbank,tpbank) = banks
    with torch.no_grad():
        a = responses(tq,tqbank,mode)
        b = responses(tp,tpbank,mode)
        if mode == 'noun':
            b = b.roll(1,1)
        target = evidence(a,b)
        if mode == 'concept':
            target = target.roll(1,1)
        if mode == 'photo':
            target = target.roll(1,2)
    x = responses(q,sq,mode)
    y = responses(p,sp,mode)
    def distance(u,v):
        pred = evidence(u,v)
        return 1 - F.cosine_similarity(pred.flatten(1),target.flatten(1),dim=1).mean()
    return distance(x,y.detach()) + cfg['photo_ratio'] * distance(x.detach(),y)
