"""Matched B/32 ablations with fresh photo sampling from epoch two."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from src.model import CustomCLIP, _load_clip_model, _retrieval_metrics
from src.train import seed_everything, get_loaders
from src.losses import relational_kd_loss
from src.modality import modality


def settings(root, cache):
    return SimpleNamespace(
        root=str(root), dataset="sketchy_2", eval_protocol="zs", max_size=224,
        seed=42, n_ctx_visual=3, prompt_depth=12, backbone="ViT-B/32",
        workers=8, batch_size=64, test_batch_size=1024, lr=.11, momentum=.95,
        weight_decay=1e-4, teacher_cache_path=str(cache), rebuild_teacher_cache=False,
        teacher_pretrain_epochs=1, teacher_pretrain_batch_size=64,
        teacher_n_ctx_visual=9, teacher_prompt_depth=12, teacher_prompt_std=.02,
        teacher_prompt_lr=.03, teacher_prompt_seed=42, teacher_prompt_gradient_checkpointing=True,
        teacher_momentum=.9, teacher_weight_decay=.001, teacher_triplet_margin=.3,
        teacher_scheduler_step_size=5, teacher_scheduler_gamma=.1, lambda_teacher_retrieval=1.5,
        lambda_domain=2., lambda_modality=2., kd_temperature=.07,
        photo_text_kd_temperature=.15, sketch_text_kd_temperature=.02,
    )


def cached_pairs(loader, path):
    # Materialize exactly epoch zero in the original order. CLIP casts inputs to half.
    if path.exists():
        return [v.cuda() for v in torch.load(path,weights_only=True,mmap=True,map_location="cpu")]
    buffers = None
    for j,batch in enumerate(loader):
        if buffers is None:
            buffers = [torch.empty((len(loader),*x.shape),dtype=torch.half if i<2 else x.dtype)
                       for i,x in enumerate(batch)]
        for v,x in zip(buffers,batch):
            v[j].copy_(x)
    torch.save(buffers,path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return [v.cuda() for v in buffers]


@torch.no_grad()
def retrieve(model, val, batch, exact=False):
    model.eval()
    a,y,b,z = val
    q,g = [torch.cat([model.encode_student_image(t,mod) for t in x.split(batch)])
           for x,mod in [(a,'sketch'),(b,'photo')]]
    sim = F.normalize(q.float(),dim=-1) @ F.normalize(g.float(),dim=-1).T
    ids = sim.topk(200).indices
    hits = (z[ids]==y[:,None]).float()
    ranks = torch.arange(1,201,device=q.device)
    ap = ((hits.cumsum(1)/ranks)*hits).sum(1)/hits.sum(1).clamp_min(1)
    p = hits.mean(1)
    scores=dict(map200=ap.mean().item(),p200=p.mean().item(),zero=(p==0).sum().item(),
                low=(p<.2).sum().item(),per_class=[p[y==i].mean().item() for i in range(21)])
    if exact:
        m,r,_,_ = _retrieval_metrics(q,g,y,z,'sketchy_2')
        scores.update(repo_map=m.item(),repo_p=r.item())
    return scores,(q,g,ids,ap,p)


def joint_score(score):
    m = score.get('repo_map',score.get('map200'))
    p = score.get('repo_p',score.get('p200'))
    return min(m-.82, p-.80), m


def shared_tokens(model, depth):
    """Select corresponding first prompt rows in the final depth blocks."""
    p = model.photo_visual_prompt
    q = model.sketch_visual_prompt
    layers = list(zip([p.ctx, *p.compound_prompts], [q.ctx, *q.compound_prompts]))
    if not 0 <= depth <= len(layers):
        raise ValueError('Invalid number of tied blocks')
    return [(x[0], y[0]) for x, y in layers[len(layers)-depth:]]


@torch.no_grad()
def tie_tokens(pairs, initial=False):
    """Project equal-rate SGD onto shared rows. Preserve variance at reset."""
    for p, q in pairs:
        shared = (p + q) * (2 ** -.5 if initial else .5)
        p.copy_(shared)
        q.copy_(shared)


def run(work,out,configs):
    started=time.time()
    cache=work/'teacher.ckpt'
    digest=hashlib.sha256(cache.read_bytes()).hexdigest()
    assert digest=="51d74cccde71f1c1b8944a2939811a5f23435b4f854e27cffe5971894c865d3f"
    args=settings((work/'root').read_text().strip(),cache)
    backbones={cfg.get('backbone',args.backbone) for cfg in configs.values()}
    args.backbone, = backbones
    args.n_ctx_visual, = {cfg.get('tokens',3) for cfg in configs.values()}
    train,vsk,vph=get_loaders(args)
    assert len(vsk.dataset)==12694 and len(vph.dataset)==12552 and len(train)==899
    assert args.backbone=="ViT-B/32"
    seed_everything(42)
    clip=_load_clip_model(args.backbone)
    model=CustomCLIP(args,clip,train.dataset.all_categories)
    model._load_persistent_teacher_cache(train.dataset)
    model.cuda()
    initial={k:x.clone() for k,x in model.named_parameters() if x.requires_grad}
    assert all('visual_prompt' in n for n in initial)
    resident = None
    if os.getenv('SBIR_RESIDENT') == '1':
        from src.resident import ResidentPairs, loader_workers
        if any(c.get('ground') or c.get('transport') for c in configs.values()):
            raise ValueError('Grounding and transport require materialized pairs')
        args.workers = loader_workers()
        resident = ResidentPairs(train, args.workers)
        args.resident = True
    else:
        pairs = cached_pairs(train, work/('pairs_'+digest[:8]+'.pt'))
    grounding = None
    if any(cfg.get('ground') for cfg in configs.values()):
        from src.modality import build_grounding
        model.eval()
        grounding = build_grounding(model, pairs)
    if any(cfg.get('transport') for cfg in configs.values()):
        from src.transport import train_transport, transport_loss
        model.eval()
        fit = train_transport(model, pairs)
    if any(cfg.get('coverage') for cfg in configs.values()):
        from src.coverage import photo_bank
        if grounding is None:
            grounding = {}
        grounding['photo_bank'] = photo_bank(train.dataset)
    if any(cfg.get('gallery') for cfg in configs.values()):
        from src.gallery import seen_gallery
        if grounding is None:
            grounding = {}
        grounding['gallery'] = seen_gallery(train.dataset)
    if any('within' in cfg for cfg in configs.values()):
        from src.conditional import reference_sets
        banks = reference_sets(train.dataset, model.get_teacher_text_features())
        if grounding is None:
            grounding = {}
        centers = []
        for _, ids, logits in reversed(banks):
            masks = F.one_hot(ids, num_classes=logits.size(1)).float().T
            centers.append((masks @ logits.float()) / masks.sum(1, keepdim=True))
        grounding['centers'] = centers
        del banks, masks, logits, ids, _
    if any('neighbor_temp' in cfg for cfg in configs.values()):
        from src.conditional import reference_sets
        if grounding is None:
            grounding = {}
        grounding['banks'] = reference_sets(train.dataset,model.get_teacher_text_features())
    if any(cfg.get('patch') for cfg in configs.values()):
        from src.spatial import build, PatchEvidence
        cache_maps = build(work,args,train.dataset,digest)
        torch.cuda.empty_cache()
    if any(cfg.get('shape') for cfg in configs.values()):
        from src.geometry import bank, shape_loss
        model.eval()
        shape_bank = bank(work,model)
        torch.cuda.empty_cache()
    args.momentum = .9
    args.lr = .1
    if (work/'val.pt').exists():
        val = torch.load(work/'val.pt',map_location='cuda',weights_only=True)
    else:
        def collect(loader):
            batches = [(x.half(), y) for x,y in loader]
            return [torch.cat(items).cuda() for items in zip(*batches)]
        val = (*collect(vsk), *collect(vph))
        torch.save([v.cpu() for v in val], work/'val.tmp')
        (work/'val.tmp').replace(work/'val.pt')
    assert len(val[1])==12694 and len(val[3])==12552
    out.mkdir(exist_ok=True, parents=True)
    results=dict(settings=vars(args),teacher_sha256=digest,classes=vsk.dataset.unseen_classes,
                 trainable=sum(x.numel() for x in initial.values()),runs={})
    if any(c.get('interaction') for c in configs.values()):
        from src.interactions import basis, interaction_loss
        student_banks = [model.get_student_text_features(d) for d in ('sketch', 'photo')]
        bases = [[basis(t) for t in banks] for banks in (student_banks, model.get_teacher_text_features())]
        results['text_ranks'] = [[b.size(1) for b in pair] for pair in bases]
    if any(c.get('redraw') for c in configs.values()):
        from src.redraw import build as redraw_bank
        redraws, results['redraw'] = redraw_bank(train.dataset, model.get_teacher_text_features()[0])
        if grounding is None:
            grounding = {}
    if any(c.get('redraw_rank') or c.get('covariance') for c in configs.values()):
        from src.redraw_rank import dictionary, pairs as references, partners, redraw_loss
        if resident is None:
            raise ValueError('Use SBIR_RESIDENT=1 for paired drawings')
        model.eval()
        frames = dictionary(model)
        references_by_kind, results['reference_pairs'] = references(train.dataset)
    if any(c.get('covariance') for c in configs.values()):
        from src.redraw_cov import RedrawCovariance
        covs = {key: RedrawCovariance(references_by_kind[key], resident.ts)
                for key in ('same', 'shuffled')}
        results['covariance_stats'] = {k: v.stats for k,v in covs.items()}
    if any(c.get('binding') or c.get('cue') for c in configs.values()):
        from src.shape_binding import bank as binding_bank, loss as binding_loss
        model.eval()
        binding, results['binding_digest'] = binding_bank(work, model, train.dataset)
        torch.cuda.empty_cache()
    if any(c.get('cue') for c in configs.values()):
        from src.cue_channel import CueChannel
        if resident is None:
            raise ValueError('Cue estimation needs seen source photo indices')
        cue = CueChannel(resident, binding)
        results['cue_diagnostics'] = cue.stats
    if any(c.get('preserve') for c in configs.values()):
        from src.preserve import Preserve
        model.eval()
        fixed = Preserve(model,resident)
        results['frozen_reference'] = fixed.stats
    modes={c['response'] for c in configs.values() if c.get('response')}
    if modes:
        from src.response import build as response_table, response_loss
        if resident is None:
            raise ValueError('Response needs the training feature bank')
        responses,results['response_stats']=response_table(resident,model.get_teacher_text_features()[0],modes)
    modes={c['inbound'] for c in configs.values() if c.get('inbound')}
    if modes:
        from src.inbound import Inbound
        inbound=Inbound(resident,grounding['photo_bank'],modes)
        results['inbound_stats']=inbound.stats
    for key,cfg in configs.items():
        best = None
        transfer = None
        if cfg.get('score_map'):
            from src.scoremap import ScoreMap
            if cfg.get('redraw_branch') != 'split' or cfg.get('redraw_rank')!='text':
                raise ValueError('ScoreMap expects two text projection branches')
            transfer = ScoreMap(frames['text'],cfg['score_map'])
        if cfg.get('occupancy'):
            from src.occupancy import Gallery
            if cfg.get('graph'):
                raise ValueError('Memory needs eager updates')
            window = Gallery(cfg)
        evidence = PatchEvidence(model,cache_maps,cfg) if cfg.get('patch') else None
        output_hook = None
        if cfg.get('output_prompts'):
            from src.output_prompts import configure
            if 'photo_lr' in cfg:
                raise ValueError('Use a single LR for shared output prompts')
            readout, output_hook = configure(model.clip_model.visual, cfg['output_prompts'])
            results.setdefault('effective_trainable', {})[key] = results['trainable'] + readout.keys.numel()
        contrast = None
        if cfg.get('patch_contrast'):
            from src.patch_contrast import PatchContrast
            contrast = PatchContrast(model.clip_model.visual, args.n_ctx_visual, cfg['patch_contrast'])
        feedback = None
        if cfg.get('feedback') or cfg.get('intermediate'):
            from src.feedback import Feedback
            feedback = Feedback(model.clip_model.visual, args.n_ctx_visual,
                                cfg.get('feedback', 0), bool(cfg.get('intermediate')))
        carry = None
        if cfg.get('carry') or cfg.get('readout'):
            from src.carry import Carry
            carry = Carry(model.clip_model.visual,args.n_ctx_visual,cfg.get('carry',0),cfg.get('readout',0)>0)
        tick=time.time()
        # Seed 42 identifies the immutable teacher. Each student seed resets
        # both visual prompts and all epoch orders, leaving the cache intact.
        trial_seed = cfg.get('student_seed',args.seed)
        seed_everything(trial_seed)
        if resident is not None:
            train.sampler.seed = cfg.get('order_seed',trial_seed)
            resident.sampling(train.sampler.seed,cfg.get('photo_seed',trial_seed))
        elif trial_seed != args.seed:
            raise ValueError('Varying student seed needs resident sampling')
        params=[p for p in model.parameters() if p.requires_grad]
        with torch.no_grad():
            for k,x in model.named_parameters():
                if k in initial: x.copy_(initial[k])
        if 'student_seed' in cfg:
            from src.model import IndependentVisualPromptLearner
            for branch,offset in [('photo',201),('sketch',202)]:
                learner = getattr(model,branch+'_visual_prompt')
                fresh = IndependentVisualPromptLearner(args.n_ctx_visual,learner.ctx.shape[1],
                                                       trial_seed+offset,args.prompt_depth)
                learner.load_state_dict(fresh.state_dict())
            params0 = [x.detach().cpu().float().numpy().tobytes()
                       for k,x in model.named_parameters() if k in initial]
            results.setdefault('init_hash',{})[key] = hashlib.sha256(b''.join(params0)).hexdigest()
        model.train()
        tied = shared_tokens(model, cfg.get('tied_depth', 0))
        if tied:
            if 'photo_lr' in cfg or cfg.get('optimizer','sgd') != 'sgd':
                raise ValueError('Tied prompts use common-rate SGD')
            tie_tokens(tied, initial=True)
        if output_hook is not None:
            params.extend(readout.parameters())
        groups = params
        if 'photo_lr' in cfg:
            groups = [dict(params=list(model.photo_visual_prompt.parameters()),lr=cfg['photo_lr']),
                      dict(params=list(model.sketch_visual_prompt.parameters()),lr=cfg['lr'])]
        if cfg.get('optimizer','sgd') == 'adamw':
            optimizer=torch.optim.AdamW(groups,lr=cfg['lr'],weight_decay=args.weight_decay)
        else:
            optimizer=torch.optim.SGD(groups,lr=cfg.get("lr",args.lr),momentum=cfg.get("momentum", args.momentum),weight_decay=args.weight_decay)
        losses=[]
        def checkpoint():
            state = {k:p.detach().cpu() for k,p in model.named_parameters() if k in initial}
            for opt in ('carry', 'feedback', 'patch_contrast'):
                if cfg.get(opt):
                    state['_' + opt] = cfg[opt]
            if output_hook is not None:
                state['_output_prompts'] = cfg['output_prompts']
                state['_output_state'] = {k:v.cpu() for k,v in readout.state_dict().items()}
            return state

        def forward_backward(batch):
            optimizer.zero_grad(set_to_none=True)
            features=model(batch)
            photo,sketch,tp,ts=features[:4]
            dom=relational_kd_loss(sketch,photo,ts,tp,args.kd_temperature)
            language=features
            if cfg.get('path_kd'):
                from src.path_kd import language_branch
                language=language_branch(features,cfg)
            mod=modality(language,cfg,batch[-1],grounding)
            if cfg.get('response'):
                mod=mod+cfg['response_weight']*response_loss(photo,features[5],tp,responses[cfg['response']])
            if cfg.get('preserve'):
                if cfg.get('graph'):
                    raise ValueError('Frozen targets require current indices')
                indices = resident.orders[epoch][:,j]
                mod = mod + cfg['keep_weight']*fixed.loss(features,indices,cfg['preserve'])
            if cfg.get('inbound'):
                if cfg.get('graph'):
                    raise ValueError('Inbound supervision needs the current photo indices')
                term=inbound.loss(features,resident.orders[epoch][:,j],cfg['inbound'])
                mod=mod+cfg['inbound_weight']*term
            if cfg.get('implicit'):
                from src.implicit import loss as implicit_loss
                mod = mod + cfg['implicit_weight']*implicit_loss(features,batch[-1],cfg)
            if cfg.get('cue'):
                if cfg.get('graph'):
                    raise ValueError('Cue supervision needs current row indices')
                row_ids = resident.orders[epoch][:, j]
                mod = mod + cfg['cue_weight'] * cue.loss(features, row_ids, cfg)
            if cfg.get('binding'):
                mod = mod + cfg['binding_weight'] * binding_loss(features,binding,cfg)
            if cfg.get('covariance'):
                if cfg.get('graph'):
                    raise ValueError('Covariance requires indices for each batch')
                cov = covs[cfg['group']]
                rows = resident.orders[epoch][0,j]
                mod = mod + cfg['cov_weight'] * cov.loss(rows, sketch, photo, tp, frames, cfg)
            if cfg.get('redraw_rank'):
                idx = peers[resident.orders[epoch][0,j]]
                weight=cfg['redraw_weight']
                if cfg.get('fade_redraw'):
                    from src.redraw_rank import fade
                    weight*=fade(epoch,j,len(train))
                mod = mod + weight * redraw_loss(model,features,resident,idx,frames,cfg,transfer)
            if cfg.get('occupancy'):
                mod = mod + cfg.get('set_weight', .25) * window(features)
            if cfg.get('concept_order'):
                from src.concept_order import concept_order
                mod = mod + cfg.get('edit_weight', 1.) * concept_order(features, cfg)
            if cfg.get('interaction'):
                term = interaction_loss(features, bases, cfg['interaction'])
                mod = mod + cfg.get('interaction_weight', .25) * term
            if cfg.get('shape'):
                mod = mod + cfg['shape'] * shape_loss(features,shape_bank,cfg)
            if evidence:
                mod = mod + cfg['patch'] * evidence.loss(features,order[j],batch[-1])
            if cfg.get('intermediate'):
                mod = mod + cfg['intermediate'] * feedback.loss(features, batch[-1], cfg)
            if cfg.get('readout'):
                mod = mod + cfg['readout'] * carry.loss(features, batch[-1], cfg)
            if cfg.get('exchange'):
                from src.prompt_transfer import exchanged_sketch
                mod = mod + cfg.get('exchange_weight',.5) * exchanged_sketch(model,batch[1],features,cfg)
            if cfg.get('view'):
                if cfg['view'] != 'identity':
                    raise ValueError('No input augmentation in the main study')
                # Preserve the exact original-input control for reproducibility.
                from src.modality import divergence, unit
                alt = model.encode_student_image(batch[1], 'sketch')
                a = unit(alt) @ unit(features[5].detach()).T
                t = unit(ts.detach()) @ unit(features[7].detach()).T
                mod = mod + cfg.get('view_weight', .5) * divergence(a/.02,t/.02)
            if cfg.get('transport'):
                mod = mod + cfg['transport'] * transport_loss(features, fit, cfg.get('residual', True))
            loss=args.lambda_domain*dom+cfg.get("cm_weight",args.lambda_modality)*mod
            loss.backward()
            return torch.stack([dom.detach(),mod.detach()])

        for epoch in range(cfg.get("epochs",5)):
            if cfg.get('redraw_rank'):
                if cfg.get('graph'):
                    raise ValueError('Extra sketch requires fresh indices')
                if cfg.get('group') == 'different':
                    from src.redraw_rank import disjoint
                    g = references_by_kind['same']
                    peers = disjoint(g,references_by_kind['labels'],epoch)
                    count = int((g != g[peers]).sum())
                    assert count == results['reference_pairs']['same']['valid']
                    results['reference_pairs'][f'different_{epoch}'] = dict(valid=count,same_photo=0)
                    peers = peers.cuda()
                else:
                    peers = partners(references_by_kind[cfg.get('group','same')],epoch).cuda()
            if evidence or cfg.get('redraw'):
                if cfg.get('graph'):
                    raise ValueError('Patch and redraw KD require per-batch indices')
                train.sampler.epoch = epoch
                order = torch.tensor([i for _,i in train.sampler][:len(train)*args.batch_size],device='cuda').view(len(train),-1)
            train.sampler.epoch = epoch
            model.train()
            losses=[]
            if epoch in cfg.get("decay",[]):
                for group in optimizer.param_groups: group["lr"] *= .2
            running=[p.detach().clone() for p in params]
            graph = None
            static = None
            if resident is not None:
                batches = resident.epoch(epoch)
            elif epoch == 0:
                batches = zip(*pairs)
            else:
                batches = ([x.cuda(non_blocking=True) for x in batch] for batch in train)
            observe_steps=set(cfg.get('observe_steps', []))
            if observe_steps and (not cfg.get('exact') or cfg.get('diagnostic_avg',True)
                                  or not all(0 < step < len(train) for step in observe_steps)):
                raise ValueError('Use exact intermediate scores, valid updates and no averages')
            selected=None
            def observe(step,result):
                nonlocal selected
                record=dict(batch=step,update=epoch*len(train)+step,
                            **{k:result[k] for k in ('repo_map','repo_p','zero','low')})
                results.setdefault('curves',{}).setdefault(key,[]).append(record)
                if selected is None or joint_score(record)>joint_score(selected[0]):
                    selected=record,[p.detach().clone() for p in params]
            for j,batch in enumerate(batches):
                if cfg.get('redraw'):
                    grounding['redraw'] = redraws[cfg['redraw']].index_select(0, order[j])
                if not cfg.get('graph') or j<4:
                    if cfg.get('graph'):
                        side = torch.cuda.Stream()
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            stats = forward_backward(batch)
                        torch.cuda.current_stream().wait_stream(side)
                    else:
                        stats = forward_backward(batch)
                else:
                    if graph is None:
                        static = [x.clone() for x in batch]
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = forward_backward(static)
                    else:
                        for buf,x in zip(static,batch):
                            buf.copy_(x)
                    graph.replay()
                    stats = captured.clone()
                optimizer.step()
                if tied:
                    tie_tokens(tied)
                losses.append(stats)
                if j+1 in observe_steps:
                    intermediate,_extra=retrieve(model,val,args.test_batch_size,True)
                    observe(j+1,intermediate)
                    del _extra
                    model.train()
                if cfg.get("diagnostic_avg",True) and j>=cfg.get("start",300):
                    with torch.no_grad():torch._foreach_lerp_(running,params,1./(j+1-cfg.get("start",300)))
            if 'student_seed' in cfg:
                for i,label in enumerate(('sketch_hash','photo_hash')):
                    results.setdefault(label,{}).setdefault(key,[]).append(
                        hashlib.sha256(resident.orders[epoch][i].cpu().numpy().tobytes()).hexdigest())
                results.setdefault('order_hash',{}).setdefault(key,[]).append(
                    hashlib.sha256(resident.orders[epoch].cpu().numpy().tobytes()).hexdigest())
            live=[x.detach().clone() for x in params]
            if tied:
                assert all(torch.equal(p, q) for p, q in tied)
                results.setdefault('effective_trainable', {})[key] = (
                    results['trainable'] - sum(p.numel() for p, _ in tied))
            name=key+str(epoch+1)
            avg=torch.stack(losses).mean(0).tolist()
            assert all(torch.isfinite(p).all() for p in params)
            scores,extra=retrieve(model,val,args.test_batch_size,cfg.get("exact",False))
            if observe_steps:
                observe(len(train),scores)
                record,values=selected
                if record['batch'] != len(train):
                    with torch.no_grad(): torch._foreach_copy_(params,values)
                    scores,extra=retrieve(model,val,args.test_batch_size,True)
                    if any(abs(scores[k]-record[k])>1e-6 for k in ('repo_map','repo_p')):
                        raise ValueError('Intermediate replay mismatch')
                scores['selected_update']=record['update']
                scores['steps_per_epoch']=len(train)
            torch.save(checkpoint(),out/(name+'.pt'))
            torch.save([t.cpu() for t in extra],work/(out.name+'_'+name+'.pt'))
            if cfg.get('diagnostic_avg',True):
                with torch.no_grad(): torch._foreach_copy_(params,running)
                smooth,aux=retrieve(model,val,args.test_batch_size,cfg.get('exact_avg',False))
                torch.save([t.cpu() for t in aux],work/(out.name+'_'+name+'_avg.pt'))
                torch.save(checkpoint(),out/(name+'_avg.pt'))
                results['runs'][name+'_avg']=dict(config=cfg,seconds=time.time()-tick,domain=avg[0],modality=avg[1],**smooth)
            results["runs"][name]=dict(config=cfg,seconds=time.time()-tick,domain=avg[0],modality=avg[1],**scores)
            (out/"metrics.json").write_text(json.dumps(results,indent=2))
            with torch.no_grad():torch._foreach_copy_(params,live)
            print(name,scores['map200'],scores['p200'],flush=True)
            current = joint_score(scores)
            if cfg.get('early_stop') and best is not None and current < best:
                results.setdefault('stopped', {})[key] = epoch + 1
                break
            best = current
        if evidence:
            evidence.close()
        if output_hook is not None:
            output_hook.remove()
        if contrast is not None:
            contrast.close()
        if feedback is not None:
            feedback.close()
        if carry is not None:
            carry.close()
    results["seconds"]=time.time()-started
    return results


if __name__=='__main__':
    import sys
    w,d,cfg=map(Path,sys.argv[1:])
    result=run(w,d,json.loads(cfg.read_text()))
    (d/'metrics.json').write_text(json.dumps(result,indent=2))
