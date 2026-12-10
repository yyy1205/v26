"""Isolated, untrained SlimNeck sizing and batch1/16 latency screen."""
import json
from pathlib import Path
from copy import deepcopy
from profile_model_components import ROOT,torch,YOLO,stats
from ultralytics.nn.tasks import torch_safe_load
from slimneck_candidate_modules import VoVGSCSP,SlimGSConv
from try_c3k2_ghost import costs,sha,tensors,SOURCE,ORIGINAL

OUT=ROOT/'outputs/slimneck_screen_20261127'

def build(name,down):
    dest=OUT/f'{name}_untrained.pt'
    if dest.exists():
        saved,_=torch_safe_load(str(dest))
        assert saved['candidate_design']['status']=='UNTRAINED'
        assert saved['candidate_design']['downsample_gsconv']==down
        return dest
    ckpt,_=torch_safe_load(str(SOURCE))
    m=ckpt['model']
    before={k:v.clone() for k,v in m.state_dict().items()}
    changed=[]
    torch.manual_seed(42)
    for i in (8,11,14,17, *((12,15) if down else ())):
        old=m.model[i]
        if i in (12,15):
            c1,c2=old.conv.in_channels,old.conv.out_channels
            new=SlimGSConv(c1,c2,3,2)
        else:
            c1,c2=old.cv1.conv.in_channels,old.cv2.conv.out_channels
            new=VoVGSCSP(c1,c2)
        x=torch.randn(2,c1,16,16,requires_grad=True)
        y=new(x)
        assert y.shape==(2,c2,8 if i in (12,15) else 16,8 if i in (12,15) else 16)
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
        new.zero_grad(set_to_none=True)
        new.i=old.i;new.f=old.f;new.type=type(new).__name__
        new.np=sum(p.numel() for p in new.parameters())
        m.model[i]=new.half()
        changed.append(f'model.{i}.')
    for k,v in m.state_dict().items():
        if not any(k.startswith(p) for p in changed):assert torch.equal(before[k],v),k
    ckpt.update(optimizer=None,epoch=-1,best_fitness=None,train_metrics=None,train_results=None)
    ckpt['candidate_design']=dict(status='UNTRAINED',changed=changed,downsample_gsconv=down,
        note='SiLU adaptation; e=.5, one GSBottleneck; omit upstream unused res. YAML does not encode changes.')
    with dest.open('xb') as f:torch.save(ckpt,f)
    return dest

def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):sha(p) for p in (SOURCE,ORIGINAL)}
    paths={'baseline':SOURCE,'vovgscsp':build('vovgscsp',False),'vovgscsp_gsconv':build('vovgscsp_gsconv',True)}
    models={n:YOLO(str(p)).model.float().eval().cuda() for n,p in paths.items()}
    # Both candidates have identical initialized fusion blocks.
    for i in (8,11,14,17):
        a=models['vovgscsp'].model[i].state_dict();b=models['vovgscsp_gsconv'].model[i].state_dict()
        assert all(torch.equal(a[k],b[k]) for k in a)
    result=dict(training_performed=False,device=torch.cuda.get_device_name(),precision='FP32',
        torch_version=torch.__version__,warmup=30,rounds=5,iterations_per_round=60,models={},benchmarks=[],notes=[
        'Source: cleaned MobileNetV4 best200. Backbone/head unchanged.',
        'Replace C3k2 at 8/11/14/17 by VoVGSCSP e=.5 with one GSBottleneck.',
        'Second candidate additionally replaces Conv12/15 with GSConv3 stride2.',
        'Upstream forward topology, SiLU instead of Mish; upstream unused VoVGSCSP.res omitted.',
        'Canonical upstream reshape/permute channel shuffle, not local legacy GSConv shuffle.',
        'New layers randomly initialized; no accuracy conclusion; head decode/topk may depend on predictions.',
        'GPU resident synthetic input, standard model.fuse, pure forward including decode/topk.',
        'THOP 2FLOPs/MAC; functional ops and memory movement not fully counted.'])
    for n,m in models.items():
        result['models'][n]=dict(weights=str(paths[n]),file_bytes=paths[n].stat().st_size,unfused=costs(m))
        # Verify supported Conv-BN fusion, avoiding TF32 rounding for this check.
        tf32=torch.backends.cudnn.allow_tf32;torch.backends.cudnn.allow_tf32=False
        with torch.inference_mode():
            inputs={i:torch.rand(2,c,17,19,device='cuda') for i,c in ((8,224),(11,160),(14,192),(17,256),(12,64),(15,96))}
            before={i:m.model[i](x) for i,x in inputs.items()}
            m.fuse(verbose=False)
            for i,x in inputs.items():
                torch.testing.assert_close(before[i],m.model[i](x),rtol=1e-4,atol=1e-5)
        torch.backends.cudnn.allow_tf32=tf32
        result['models'][n]['fused']=costs(m)
    with torch.inference_mode():
        for batch in (1,16):
            x=torch.rand(batch,3,640,640,device='cuda')
            shape=None
            for m in models.values():
                for _ in range(30):m(x)
                vals=list(tensors(m(x)))
                assert all(torch.isfinite(v).all() for v in vals)
                actual=[list(v.shape) for v in vals]
                if shape is None:shape=actual
                assert actual==shape
            samples={n:[] for n in models};rounds={n:[] for n in models}
            for r in range(5):
                for chunk in range(6):
                    names=list(models);shift=(r+chunk)%3;names=names[shift:]+names[:shift]
                    for n in names:
                        for _ in range(10):
                            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            a.record();models[n](x);b.record();b.synchronize()
                            samples[n].append(a.elapsed_time(b))
                for n in models:rounds[n].append(sum(samples[n][-60:])/60)
            row=dict(batch=batch,imgsz=640,models={n:dict(**stats(v),round_mean_ms=rounds[n],images_s=batch*1000/(sum(v)/len(v))) for n,v in samples.items()})
            result['benchmarks'].append(row);print(json.dumps(row),flush=True)
            result.setdefault('timing_samples',{})[str(batch)]=samples
    assert all(sha(Path(p))==h for p,h in hashes.items())
    result['original_weights_unchanged']=True
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# SlimNeck candidate screening','',*result['notes'],'',
        '| Model | Stored params M | Fused GFLOPs | File MB |','|---|---:|---:|---:|']
    for n,v in result['models'].items():
        lines.append(f"| {n} | {v['unfused']['parameters']/1e6:.6f} | {v['fused']['gflops']:.6f} | {v['file_bytes']/1e6:.6f} |")
    lines+=['','| Batch | Baseline ms/batch | VoVGSCSP ms/batch | VoVGSCSP+GSConv ms/batch |','|---|---:|---:|---:|']
    for b in result['benchmarks']:
        lines.append(f"| {b['batch']} | "+' | '.join(f"{b['models'][n]['mean_ms']:.3f}" for n in paths)+' |')
    lines+=['','Warmup30; five interleaved rounds x60 forwards per model, per batch size.',
        'No training. Original YAML rebuild loses substitutions; a dedicated trainer is required.',
        'Reference: https://github.com/AlanLi1997/slim-neck-by-gsconv/blob/master/models_inPaper.py']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
