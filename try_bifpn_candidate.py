"""Cost and synthetic latency screen, not training or an accuracy evaluation."""
import json
from pathlib import Path
from profile_model_components import ROOT,torch,YOLO,stats
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.nn.modules.conv import Conv
from bifpn_candidate_modules import WeightedFusion
from try_c3k2_ghost import costs,sha,tensors,SOURCE,ORIGINAL

OUT=ROOT/'outputs/bifpn_screen_20261127'

def build(name,skip):
    dest=OUT/f'{name}_untrained.pt'
    if dest.exists():raise FileExistsError(dest)
    ckpt,_=torch_safe_load(str(SOURCE))
    model=ckpt['model']
    before={k:v.clone() for k,v in model.state_dict().items()}
    changed=[]
    torch.manual_seed(42)
    for index,channels,out in [(7,[128,96],96),(10,[96,64],64),
                              (13,[96,96,96] if skip else [96,96],96),(16,[128,128],128)]:
        old=model.model[index]
        new=WeightedFusion(channels,out)
        x=[torch.randn(2,c,8,8,requires_grad=True) for c in channels]
        new(x).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
        new.zero_grad(set_to_none=True)
        new.i=old.i;new.f=[-1,8,2] if skip and index==13 else old.f
        new.type='WeightedFusion';new.np=sum(p.numel() for p in new.parameters())
        model.model[index]=new.half()
        block=model.model[index+1]
        block.cv1=Conv(out,block.cv1.conv.out_channels,1).half()
        block.np=sum(p.numel() for p in block.parameters())
        changed.extend([f'model.{index}.',f'model.{index+1}.cv1.'])
    for key,value in model.state_dict().items():
        if not any(key.startswith(p) for p in changed):assert torch.equal(before[key],value),key
    ckpt.update(optimizer=None,epoch=-1,best_fitness=None,train_metrics=None,train_results=None)
    ckpt['candidate_design']=dict(status='UNTRAINED',changed=changed,p4_skip=skip,
        note='P3-P5 YOLO neck adaptation. Retains C3k2 and strided Conv, not full EfficientDet neck. Original YAML does not encode changes.')
    with dest.open('xb') as f:torch.save(ckpt,f)
    return dest

def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):sha(p) for p in (SOURCE,ORIGINAL)}
    paths={'baseline':SOURCE,'weighted_fusion':build('weighted_fusion',False),'bifpn_p4skip':build('bifpn_p4skip',True)}
    models={n:YOLO(str(p)).model.float().eval().cuda() for n,p in paths.items()}
    result=dict(training_performed=False,models={},benchmarks=[],notes=[
        'Two-input weighted sum versus extra P4 lateral edge (three-input bottom-up P4 fusion).',
        'C3k2 and downsample Conv preserved; no repeated cells or EfficientDet depthwise-separable neck.',
        'Random new adapters/C3k2 input projections; accuracy unknown.',
        'THOP 2 FLOPs/MAC; fusion multiply/add estimated separately; remaining functional ops incomplete.',
        'RTX4060Ti FP32 synthetic forward only; not Jetson or full-image pipeline latency.'])
    for name,m in models.items():
        result['models'][name]=dict(file_bytes=paths[name].stat().st_size,unfused=costs(m))
        m.fuse(verbose=False)
        result['models'][name]['fused']=costs(m)
        # N weighted multiplies and N-1 adds at each fusion node, 640 input.
        extra=0 if name=='baseline' else (3*(96*40*40+64*80*80+128*20*20)+(5 if name=='bifpn_p4skip' else 3)*96*40*40)/1e9
        result['models'][name]['fusion_elementwise_gflops']=extra
    with torch.inference_mode():
        for size,batch in ((640,1),(640,16),(1280,1)):
            x=torch.rand(batch,3,size,size,device='cuda')
            shapes=None
            for m in models.values():
                for _ in range(30):m(x)
                values=list(tensors(m(x)))
                assert all(torch.isfinite(v).all() for v in values)
                actual=[list(v.shape) for v in values]
                if shapes is None:shapes=actual
                assert actual==shapes
            samples={n:[] for n in models}
            for r in range(3):
                for chunk in range(4):
                    names=list(models);shift=(r+chunk)%3;names=names[shift:]+names[:shift]
                    for n in names:
                        for _ in range(10):
                            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            a.record();models[n](x);b.record();b.synchronize()
                            samples[n].append(a.elapsed_time(b))
            row=dict(size=size,batch=batch,models={n:stats(v) for n,v in samples.items()})
            result['benchmarks'].append(row);print(json.dumps(row),flush=True)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    result['original_weights_unchanged']=True
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# BiFPN-style P3-P5 screening','',*result['notes'],'',
        '| Model | Params M | Fused GFLOPs | Extra fusion GFLOPs | File MB |','|---|---:|---:|---:|---:|']
    for n,v in result['models'].items():
        lines.append(f"| {n} | {v['unfused']['parameters']/1e6:.6f} | {v['fused']['gflops']:.6f} | {v['fusion_elementwise_gflops']:.6f} | {v['file_bytes']/1e6:.6f} |")
    lines+=['','| Input/batch | Baseline ms | Weighted fusion ms | P4 skip ms |','|---|---:|---:|---:|']
    for b in result['benchmarks']:
        lines.append(f"| {b['size']}/{b['batch']} | "+' | '.join(f"{b['models'][n]['mean_ms']:.3f}" for n in paths)+' |')
    lines+=['','Warmup30, 3 interleaved rounds of 40 forwards per model. New predictions may affect head topk latency.',
        'No training. Do not load the original YAML for candidate training; use a topology-preserving trainer.',
        'Reference: https://research.google/pubs/efficientdet-scalable-and-efficient-object-detection/']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
