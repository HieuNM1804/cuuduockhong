from pathlib import Path
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def reference_sets(dataset, text):
    """Teachers only, with the same class order as the student text bank."""
    def build(photos, paths, vectors):
        ids = torch.tensor([dataset.category_to_label[Path(x).parent.name] for x in paths], device=vectors.device)
        if not torch.bincount(ids,minlength=len(dataset.all_categories)).all():
            raise ValueError('Missing seen examples')
        bank = normalize(photos.to(vectors.device).float())
        return bank, ids, bank @ normalize(vectors.float()).T
    return (build(dataset.teacher_photo_features, dataset.all_photo_paths, text[1]),
            build(dataset.teacher_sketch_features, dataset.all_sketches_path, text[0]))


@torch.no_grad()
def conditional_logits(query, labels, bank, temperature):
    keys, ids, scores = bank
    # Zero denotes the uniform conditional distribution in our ablation.
    if temperature < 0:
        raise ValueError('Expected nonnegative temperature')
    valid = labels[:,None] == ids[None,:]
    sim = normalize(query.float()) @ keys.T if temperature else torch.zeros_like(valid,dtype=torch.float32)
    alpha = (sim / (temperature or 1.)).masked_fill(~valid,-torch.inf).softmax(-1)
    return alpha @ scores


@torch.no_grad()
def neighbors(teachers, images, labels, banks, cfg):
    out=[]
    for own, query, bank in zip(teachers,images,banks):
        opposite = conditional_logits(query,labels,bank,cfg['neighbor_temp'])
        out.append(own.detach().lerp(opposite,cfg.get('share',.5)))
    return out
