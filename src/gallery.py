from pathlib import Path
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def class_means(features, labels, classes):
    labels = labels.to(features.device, dtype=torch.long)
    counts = torch.bincount(labels, minlength=classes)
    if len(counts) != classes or not counts.all():
        raise ValueError('Missing or out-of-range seen class')
    assignment = torch.nn.functional.one_hot(labels,classes).T.float().contiguous()
    return assignment @ normalize(features.float()) / counts[:,None]


@torch.no_grad()
def seen_gallery(dataset):
    # The teacher cache is aligned with all_photo_paths by its fingerprint.
    labels = [dataset.category_to_label[Path(p).parent.name] for p in dataset.all_photo_paths]
    return class_means(dataset.teacher_photo_features.cuda(), torch.tensor(labels),len(dataset.all_categories))


@torch.no_grad()
def gallery_target(text, teacher, centers, labels, mix, keep_mass=True):
    """Expected teacher similarity for uniform sampling within each seen photo class."""
    if not 0 <= mix <= 1:
        raise ValueError('Expected a mixture coefficient in [0,1]')
    sim = normalize(teacher.float()) @ centers.T
    # Compare confusion structure separately from difficulty. Match the
    # location and scale of the two sets of logits on incorrect classes.
    hit = torch.arange(text.size(1),device=labels.device)[None,:] == labels[:,None]
    def stats(x):
        n = x.size(1) - 1
        mu = x.masked_fill(hit,0).sum(1,keepdim=True)/n
        sd = ((x-mu).masked_fill(hit,0).square().sum(1,keepdim=True)/n).sqrt()
        return mu, sd
    mu,sigma = stats(sim)
    offset,scale = stats(text)
    candidate = (sim-mu) * (scale/sigma.clamp_min(1.e-6)) + offset
    target = text.lerp(candidate,mix)
    if keep_mass:
        def partition(x):
            return x.masked_fill(hit,-torch.inf).logsumexp(-1,keepdim=True)
        target = torch.where(hit,text,target+(partition(text)-partition(target)))
    return target
