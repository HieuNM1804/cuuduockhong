"""Distill where the teacher finds evidence for competing text concepts."""
import torch
import torch.nn.functional as F
from src.modality import divergence, unit


def maps(visual, x, n, text):
    patches = x[:,1:n*n+1]
    tokens = visual.ln_post(patches) @ visual.proj
    values = unit(tokens) @ unit(text.detach()).T
    if n == 7:
        return values
    # The 16 teacher patches along an axis each cover 14 pixels. Aggregate
    # exactly by overlap with the student's seven 32-pixel intervals.
    a = torch.arange(224,device=x.device)
    w = F.one_hot(a//32,7).float().T @ F.one_hot(a//14,16).float() / 32
    z = values.reshape(len(x),16,16,-1)
    return torch.einsum('ay,byxc,dx->badc',w,z,w).flatten(1,2)


@torch.no_grad()
def build(work, args, dataset, digest):
    import open_clip
    from src.model import _build_teacher_prompts
    from src.dataset import TeacherFeatureDataset
    path = work/('evidence_'+digest[:12]+'.pt')
    import shutil
    drive = work.parent/'drive/MyDrive/KD-SBIR-A100'/path.name
    if not path.exists() and drive.is_file():
        shutil.copyfile(drive,path)
    if path.is_file():
        output = torch.load(path,map_location='cpu',weights_only=True)
        if output.shape != (len(dataset),49,104) or not torch.isfinite(output).all():
            raise ValueError('Invalid patch cache')
        return output
    state=torch.load(work/'teacher.ckpt',map_location='cpu',weights_only=True)
    teacher=open_clip.create_model('ViT-H-14-quickgelu',pretrained='dfn5b',precision='fp16',device='cuda').eval()
    encoder=_build_teacher_prompts(args,teacher)
    encoder.load_state_dict(state['teacher_prompt_state_dict'],strict=True)
    encoder.eval()
    visual=teacher.visual
    text=state['teacher_sketch_text'].cuda()
    acc=[]
    def capture(block,inputs,out):
        if not visual.transformer.batch_first:
            out=out.transpose(0,1)
        assert out.size(1)==266
        acc.append(maps(visual,out,16,text).half().cpu())
    hook=visual.transformer.resblocks[-1].register_forward_hook(capture)
    loader=torch.utils.data.DataLoader(TeacherFeatureDataset(dataset.all_sketches_path,224),batch_size=96,num_workers=6,pin_memory=True)
    offset=0
    for batch in loader:
        y=encoder(batch.half().cuda(),'sketch')
        ref=dataset.teacher_sketch_features[offset:offset+len(y)].cuda()
        if (unit(y)*unit(ref)).sum(1).min()<.99:
            raise RuntimeError('Sketch-teacher cache alignment failed')
        offset+=len(y)
    hook.remove()
    output=torch.cat(acc)
    assert len(output)==len(dataset) and torch.isfinite(output).all()
    torch.save(output,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    if drive.parent.is_dir() and not drive.exists():
        shutil.copyfile(path, drive.with_suffix('.part'))
        drive.with_suffix('.part').replace(drive)
    return output

class PatchEvidence:
    def __init__(self, model, cache, cfg):
        self.visual = model.clip_model.visual
        self.cfg = cfg
        self.cache = cache.cuda()
        self.tokens = None
        self.handle = self.visual.transformer.resblocks[-1].register_forward_hook(self.capture)

    def capture(self, block, inputs, output):
        if torch.is_grad_enabled():
            # The sketch is encoded last in CustomCLIP.forward.
            self.tokens = output.transpose(0,1)

    def loss(self, features, indices, labels):
        sketch = maps(self.visual,self.tokens,7,features[5])
        self.tokens = None
        teacher = self.cache[indices].float()
        return patch_loss(sketch,teacher,labels,self.cfg)

    def close(self):
        self.handle.remove()
        self.tokens = None


def patch_loss(sketch, teacher, labels, cfg):
    # For each seen text, contrast patches within an image after removing
    # patch-wise bias that affects all class logits equally.
    temp = cfg.get('patch_temp',.025)
    def logits(x):
        z = (x - x.mean(-1,keepdim=True)).transpose(1,2)
        if cfg.get('patch_mode')=='true':
            z = z.gather(1,labels[:,None,None].expand(-1,1,z.shape[-1]))
        return z / temp
    return divergence(logits(sketch),logits(teacher.detach()))
