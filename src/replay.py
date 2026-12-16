"""Reload a saved visual prompt and score raw Sketchy2 ZS images on Colab."""
import argparse
import hashlib
import json
from pathlib import Path
from src.ablate import settings, get_loaders, CustomCLIP, _load_clip_model, retrieve
import torch


def load_prompt(model, path):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    if hasattr(model, '_output_hook'):
        model._output_hook.remove()
        del model._output_hook
    readout = weights.pop('_output_prompts', None)
    if readout:
        from src.output_prompts import configure
        _, model._output_hook = configure(model.clip_model.visual, readout, weights.pop('_output_state'))
    contrast = weights.pop('_patch_contrast', None)
    if hasattr(model, '_patch_contrast'):
        model._patch_contrast.close()
        del model._patch_contrast
    if contrast:
        from src.patch_contrast import PatchContrast
        model._patch_contrast = PatchContrast(model.clip_model.visual, weights['photo_visual_prompt.ctx'].size(0), contrast)
    feedback = weights.pop('_feedback', 0.)
    if hasattr(model, '_feedback'):
        model._feedback.close()
        del model._feedback
    if feedback:
        from src.feedback import Feedback
        model._feedback = Feedback(model.clip_model.visual, weights['photo_visual_prompt.ctx'].size(0), feedback)
    strength = weights.pop('_carry',0.)
    if hasattr(model, '_carry'):
        model._carry.close()
        del model._carry
    if strength:
        from src.carry import Carry
        model._carry = Carry(model.clip_model.visual,weights['photo_visual_prompt.ctx'].size(0),strength)
    expected = {k for k, v in model.named_parameters() if v.requires_grad}
    if set(weights) != expected or not all('visual_prompt' in k for k in expected):
        raise ValueError('Missing or unexpected prompt weights')
    model.load_state_dict(weights, strict=False)


def images(loader):
    batches = [(x.half(), y) for x, y in loader]
    return [torch.cat(v).cuda() for v in zip(*batches)]


def evaluate(root, prompts, output):
    args = settings(root, '')
    args.teacher_cache_path = ''
    args.backbone = 'ViT-B/32'
    args.test_batch_size = 1024
    args.n_ctx_visual = torch.load(prompts[0], map_location="cpu", weights_only=True)["photo_visual_prompt.ctx"].size(0)
    train, sk, ph = get_loaders(args)
    assert len(sk.dataset) == 12694 and len(ph.dataset) == 12552
    model = CustomCLIP(args, _load_clip_model(args.backbone), train.dataset.all_categories).cuda()
    val = (*images(sk), *images(ph))
    classes = sk.dataset.unseen_classes
    results = {'classes': classes, 'gpu': torch.cuda.get_device_name(), 'runs': {}}
    for path in prompts:
        load_prompt(model, path)
        score, (_, _, idx, ap, prec) = retrieve(model, val, args.test_batch_size, True)
        score['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        score['errors'] = {}
        for i, name in enumerate(classes):
            counts = val[3][idx[val[1] == i]].flatten().bincount(minlength=len(classes))
            counts[i] = 0
            score['errors'][name] = {classes[j]: int(counts[j]) for j in counts.topk(2).indices.tolist()}
        results['runs'][path.stem] = score
        print(path.stem, score['repo_map'], score['repo_p'], flush=True)
        output.write_text(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('prompts', nargs='+', type=Path)
    a = parser.parse_args()
    evaluate(a.root, a.prompts, a.output)
