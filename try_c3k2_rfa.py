"""Untrained RFAConv candidate sizing and interleaved forward-only benchmarks."""
import json
from pathlib import Path
from profile_model_components import ROOT,torch,YOLO,stats
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.nn.modules.block import C3k2,C3k,Bottleneck
from rfa_candidate_modules import RFAConv, verify_and_deploy
from try_c3k2_ghost import costs,sha,tensors,SOURCE,ORIGINAL

OUT=ROOT/'outputs/c3k2_rfa_candidates'


def build(name,layers):
    dest=OUT/f'{name}_untrained.pt'
    if dest.exists():
        saved,_=torch_safe_load(str(dest))
        assert saved['candidate_design']['status']=='UNTRAINED'
        assert saved['candidate_design']['layers']==list(layers)
        return dest
    ckpt,_=torch_safe_load(str(SOURCE))
    assert ckpt.get('ema') is None
    model=ckpt['model']
    before={k:v.clone() for k,v in model.state_dict().items()}
    changed=[]
    torch.manual_seed(42)
    for i in layers:
        outer=model.model[i]
        assert isinstance(outer,C3k2)
        for j,inner in enumerate(outer.m):
            assert isinstance(inner,C3k)
            for k,old in enumerate(inner.m):
                assert isinstance(old,Bottleneck)
                c=old.cv1.conv.in_channels
                assert c==old.cv2.conv.out_channels
                for attr in ('cv1','cv2'):
                    prev=getattr(old,attr).conv
                    assert prev.kernel_size==(3,3) and prev.groups==1
                    new=RFAConv(prev.in_channels,prev.out_channels,3,1)
                    x=torch.randn(2,prev.in_channels,8,8,requires_grad=True)
                    new(x).square().mean().backward()
                    assert x.grad is not None and torch.isfinite(x.grad).all()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
                    new.zero_grad(set_to_none=True)
                    setattr(old,attr,new.half())
                    changed.append(f'model.{i}.m.{j}.m.{k}.{attr}.')
        outer.np=sum(p.numel() for p in outer.parameters())
    for k,v in model.state_dict().items():
        if not any(k.startswith(p) for p in changed):assert torch.equal(before[k],v),k
    ckpt.update(optimizer=None,epoch=-1,best_fitness=None,train_metrics=None,train_results=None)
    ckpt['candidate_design']=dict(status='UNTRAINED',layers=list(layers),changed=changed,kernel=3,replaced_conv_count=len(changed),
        activation='ReLU',deployment='conv_bn_fusion',note='Outer C3k2/C3k unchanged. Original YAML does not encode replacements.')
    with dest.open('xb') as f:torch.save(ckpt,f)
    return dest


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):sha(p) for p in (SOURCE,ORIGINAL)}
    paths={'baseline':SOURCE,'rfa_layer11':build('rfa_layer11',(11,)),
           'rfa_all4':build('rfa_all4',(8,11,14,17))}
    models={n:YOLO(str(p)).model.float().eval().cuda() for n,p in paths.items()}
    result=dict(training_performed=False,device=torch.cuda.get_device_name(),threads=4,precision='FP32',
        warmup=30,rounds=3,iterations_per_round=40,models={},benchmarks=[],
        notes=['Official group-based RFAConv replaces cv1 and cv2 (3x3) of inner Bottlenecks.',
               'Outer C3k2/C3k topology and 1x1 projections preserved. New blocks random initialized.',
               'THOP estimate:2FLOPs/MAC; functional ops incompletely counted.',
               'Synthetic GPU-resident inputs; pure network forward includes decoding/topk, excludes IO/preprocessing/external fusion.',
               'No accuracy claims. Original YAML rebuild would lose replacement structure.'])
    for n,m in models.items():
        result['models'][n]=dict(weights=str(paths[n]),file_bytes=paths[n].stat().st_size,unfused=costs(m))
        result['models'][n]['deployment_checks']=verify_and_deploy(m)
        m.fuse(verbose=False)
        result['models'][n]['fused']=costs(m)
    with torch.inference_mode():
        for size,batch in ((640,1),(640,16),(960,1),(1280,1)):
            x=torch.rand(batch,3,size,size,device='cuda')
            shapes=None
            for m in models.values():
                for _ in range(30):m(x)
                output=list(tensors(m(x)))
                assert all(torch.isfinite(v).all() for v in output)
                actual=[list(v.shape) for v in output]
                if shapes is None:shapes=actual
                assert actual==shapes
            torch.cuda.synchronize()
            samples={n:[] for n in models}; rounds={n:[] for n in models}
            for r in range(3):
                for chunk in range(4):
                    names=list(models); shift=(r+chunk)%3; names=names[shift:]+names[:shift]
                    for n in names:
                        for _ in range(10):
                            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            a.record(); models[n](x); b.record(); b.synchronize()
                            samples[n].append(a.elapsed_time(b))
                for n in models:rounds[n].append(sum(samples[n][-40:])/40)
            row=dict(size=size,batch=batch,models={n:dict(**stats(v),round_mean_ms=rounds[n]) for n,v in samples.items()})
            result['benchmarks'].append(row); print(json.dumps(row),flush=True)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    result['original_weights_unchanged']=True
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# RFAConv screening', '',
        'UNTRAINED. Inner Bottleneck 3x3 convolutions replaced with group-based RFAConv; 1x1 layers and residuals preserved.',
        'Outer C3k2/C3k topology remains unchanged. Conv-BN fusion verified before benchmarking.', '',
        '| Model | Stored params M | File MB | Unfused GFLOPs | Deployment GFLOPs |',
        '|---|---:|---:|---:|---:|']
    for n,m in result['models'].items():
        lines.append(f"| {n} | {m['unfused']['parameters']/1e6:.6f} | {m['file_bytes']/1e6:.6f} | {m['unfused']['gflops']:.6f} | {m['fused']['gflops']:.6f} |")
    lines+=['','| Input | Batch | Baseline ms | Layer11 ms | All4 ms |','|---|---:|---:|---:|---:|']
    for b in result['benchmarks']:
        vals=[b['models'][n]['mean_ms'] for n in paths]
        lines.append(f"| {b['size']} | {b['batch']} | "+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines+=['','RTX4060Ti FP32. Synthetic resident inputs. Warmup30, interleaved3 rounds x40 iterations.',
        'Forward only including decoder/topk; no image IO, preprocessing, external postprocessing or tracking.',
        'THOP does not count the functional softmax/product/residual and all functional head operations.',
        'New blocks randomly initialized: accuracy unknown; random predictions can affect topk timing.',
        'Original checkpoints unchanged; training from original YAML does not preserve this surgery.',
        'Reference: https://github.com/Liuchen1997/RFAConv/blob/main/model.py']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result['models']),flush=True)


if __name__=='__main__':main()
