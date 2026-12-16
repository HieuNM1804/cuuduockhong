"""Training-only prompt exchange for sketch text distillation."""
from src.modality import unit, divergence


def combine(sketch, photo, mode):
    if mode == 'native':
        return sketch
    if mode == 'swap':
        return photo
    if mode == 'mean':
        return sketch + .5 * (photo.mean(0) - sketch.mean(0))
    if mode == 'center':
        return sketch - sketch.mean(0) + photo.mean(0)
    raise ValueError('Unknown prompt coupling')


def exchanged_sketch(model, image, features, cfg):
    """Keep low-level prompt tokens private. Route semantic supervision at depth."""
    s0, sd = model.get_visual_prompt('sketch')
    p0, pd = model.get_visual_prompt('photo')
    start = cfg.get('start_layer', 6)
    if not 0 <= start <= len(sd):
        raise ValueError('Invalid prompt depth')
    tokens = [s if i < start else combine(s,p,cfg['exchange'])
              for i,(s,p) in enumerate(zip([s0]+sd,[p0]+pd))]
    x = model.clip_model.visual(image.type(model.dtype),tokens[0],tokens[1:])
    x = x / x.norm(dim=-1,keepdim=True)
    logits = unit(x) @ unit(features[5].detach()).T
    target = unit(features[3].detach()) @ unit(features[7].detach()).T
    return divergence(logits/cfg.get('sk',.02),target/cfg.get('sk_t',.02))
