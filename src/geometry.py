"""Transfer geometry through generic, category-free text contrasts."""
import hashlib
import torch
from src.modality import unit, divergence

PAIRS = ('round|angular','curved|straight','symmetrical|asymmetrical',
         'long|short','tall|wide','vertical|horizontal','solid|hollow',
         'smooth|rough','narrow|broad','simple|intricate','flat|bulging',
         'regular|irregular','rigid|flexible','conical|cylindrical',
         'tapered|uniform','slender|thick','rectangular|oval',
         'sharp|blunt','connected|disconnected','organic|geometric',
         'convex|concave','parallel|intersecting','clustered|isolated',
         'sparse|dense','open|closed','continuous|broken','striped|plain',
         'pointed|rounded','curled|extended','branched|unbranched',
         'diagonal|upright','balanced|lopsided')

@torch.no_grad()
def bank(work, model):
    import open_clip
    from clip import clip
    texts = [f'a {domain} of an object with a {word} shape.'
             for domain in ('sketch','photo') for pair in PAIRS for word in pair.split('|')]
    key = hashlib.sha256(str(texts).encode()).hexdigest()[:16]
    file = work / ('geometry_'+key+'.pt')
    if file.exists():
        return torch.load(file,map_location='cuda',weights_only=True)
    enc = open_clip.create_model('ViT-H-14-quickgelu',pretrained='dfn5b',precision='fp16',device='cuda').eval()
    tok = open_clip.get_tokenizer('ViT-H-14-quickgelu')
    def contrasts(x):
        pos,neg = unit(x).reshape(2,len(PAIRS),2,-1).unbind(2)
        return unit(pos-neg)
    data = [contrasts(model.clip_model.encode_text(clip.tokenize(texts).cuda())),
            contrasts(enc.encode_text(tok(texts).cuda()))]
    torch.save(data,file.with_suffix('.tmp'))
    file.with_suffix('.tmp').replace(file)
    return data


def shape_loss(features, banks, cfg):
    p,q,tp,tq = features[:4]
    scale = cfg.get('shape_temp',.035)
    def score(x,a):
        z = unit(x) @ a.detach().T
        return (z-z.mean(0,keepdim=True))/scale
    (sq,sp),(aq,ap) = banks
    stud = [score(q,sq),score(p,sp)]
    teach = [score(tq.detach(),aq),score(tp.detach(),ap)]
    def binary(z):
        return torch.stack((z,-z),dim=-1)
    if cfg.get('shared_shape'):
        teach = [sum(teach)/2]*2
    return sum(divergence(binary(x),binary(t)) for x,t in zip(stud,teach))
