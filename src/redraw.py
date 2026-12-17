"""Predict the semantic response of a separate drawing of the same reference."""
from pathlib import Path
import torch
from torch.nn.functional import normalize


def ids(paths, photos):
    refs = {(Path(p).parent.name, Path(p).stem) for p in photos}
    groups, classes, tags, labels = {}, {}, [], []
    for i, path in enumerate(paths):
        p = Path(path)
        stem, sep, n = p.stem.rpartition('-')
        c = p.parent.name
        key = (c, stem) if sep and n.isdigit() and (c, stem) in refs else (c, None, i)
        tags.append(groups.setdefault(key, len(groups)))
        labels.append(classes.setdefault(c, len(classes)))
    return torch.tensor(tags), torch.tensor(labels)


def peers(logits, groups):
    size = torch.bincount(groups)[groups, None]
    total = logits.new_zeros((int(groups.max())+1, logits.size(1)))
    total.index_add_(0, groups, logits)
    other = (total[groups] - logits) / (size - 1).clamp_min(1)
    return torch.where(size > 1, other, logits), size.flatten() > 1


def crossfit(x, y, labels, valid, folds=4):
    # Class-disjoint prediction. No redraw or current-category example is
    # available to the predictor at the point where its targets are made.
    prediction = x.clone()
    for f in range(folds):
        test = labels.remainder(folds).eq(f)
        train = ~test & valid
        a, b = x[train], y[train]
        if not len(a):
            raise ValueError('No references in training fold')
        mu, nu = a.mean(0), b.mean(0)
        a = a - mu
        gram = a.T @ a
        gram.diagonal().add_(gram.diag().mean().clamp_min(1e-10) * .01)
        w = torch.linalg.solve(gram, a.T @ (b - nu))
        prediction[test] = (x[test] - mu) @ w + nu
    return prediction


def shuffled_groups(groups, labels):
    rng = torch.Generator().manual_seed(42)
    out = groups.clone()
    for label in labels.unique():
        rows = (labels == label).nonzero().flatten()
        out[rows] = groups[rows[torch.randperm(len(rows), generator=rng)]]
    return out


@torch.no_grad()
def build(dataset, text):
    groups, labels = ids(dataset.all_sketches_path, dataset.all_photo_paths)
    sizes = torch.bincount(groups)
    info = dict(total=len(labels), paired=int(sizes[sizes > 1].sum()),
                references=int((sizes > 1).sum()), largest=int(sizes.max()))
    print('Redraw audit', info, flush=True)
    if info['paired'] < len(labels) // 2:
        raise ValueError('Insufficient matched references. Inspect IDs ' + str([
            Path(f).name for f in dataset.all_sketches_path[:3]+dataset.all_photo_paths[:3]]))
    sk = normalize(dataset.teacher_sketch_features.to(text.device).float(), dim=-1)
    x = (sk @ normalize(text.float(), dim=-1).T).cpu().double()
    x = x - x.mean(1, keepdim=True)
    outputs = {}
    for name, g in [('same', groups), ('shuffle', shuffled_groups(groups, labels))]:
        y, valid = peers(x, g)
        pred = crossfit(x, y, labels, valid)
        info[name] = dict(raw_mse=(x[valid]-y[valid]).square().mean().item(),
                          held_class_mse=(pred[valid]-y[valid]).square().mean().item())
        outputs[name] = y.float().to(text.device)
        outputs[name + 'predict'] = pred.float().to(text.device)
    return outputs, info
