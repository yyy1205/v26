"""Untrained RepViT-style candidate sizing and interleaved forward-only benchmarks."""
import json
from pathlib import Path
from profile_model_components import ROOT,torch,YOLO,stats
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.nn.modules.block import C3k2,C3k,Bottleneck
from repvit_candidate_modules import RepViTInnerBlock, verify_and_deploy
from try_c3k2_ghost import costs,sha,tensors,SOURCE,ORIGINAL

OUT=ROOT/'outputs/c3k2_repvit_candidates'


def build(name,layers):
    dest=OUT/f'{name}_untrained.pt'
    if dest.exists():raise FileExistsError(dest)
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
                new=RepViTInnerBlock(c)
                # Check trainability and finite gradients before saving candidate.
                x=torch.randn(2,c,8,8,requires_grad=True)
                new(x).square().mean().backward()
                assert x.grad is not None and torch.isfinite(x.grad).all()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
                new.zero_grad(set_to_none=True)
                inner.m[k]=new.half()
                changed.append(f'model.{i}.m.{j}.m.{k}.')
        outer.np=sum(p.numel() for p in outer.parameters())
    for k,v in model.state_dict().items():
        if not any(k.startswith(p) for p in changed):assert torch.equal(before[k],v),k
    ckpt.update(optimizer=None,epoch=-1,best_fitness=None,train_metrics=None,train_results=None)
    ckpt['candidate_design']=dict(status='UNTRAINED',layers=list(layers),changed=changed,expansion=2,use_se=False,
        activation='GELU',deployment='explicit_branch_fusion',note='Outer C3k2/C3k unchanged. Original YAML does not encode replacements.')
    with dest.open('xb') as f:torch.save(ckpt,f)
    return dest


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):sha(p) for p in (SOURCE,ORIGINAL)}
    paths={'baseline':SOURCE,'repvit_layer11':build('repvit_layer11',(11,)),
           'repvit_all4':build('repvit_all4',(8,11,14,17))}
    models={n:YOLO(str(p)).model.float().eval().cuda() for n,p in paths.items()}
    result=dict(training_performed=False,device=torch.cuda.get_device_name(),threads=4,precision='FP32',
        warmup=30,rounds=3,iterations_per_round=40,models={},benchmarks=[],
        notes=['RepViT-style spatial reparameterization + pointwise expansion2/GELU/residual, no SE.',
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
    lines=['# RepViT候选初筛','',
        '未训练。保留C3k2/C3k外部结构，内部使用RepViT式空间重参数化和通道混合，扩展2倍、GELU、无SE。测速前显式完成部署融合。',
        'A仅替换第11层内部2个Bottleneck；B替换第8/11/14/17层内部共8个。原权重不变。','',
        '| 模型 | 参数M | 文件MB | 未融合GFLOPs | 标准推理GFLOPs |', '|---|---:|---:|---:|---:|']
    for n,m in result['models'].items():
        lines.append(f"| {n} | {m['unfused']['parameters']/1e6:.6f} | {m['file_bytes']/1e6:.6f} | {m['unfused']['gflops']:.6f} | {m['fused']['gflops']:.6f} |")
    lines+=['','| 输入 | batch | 基线ms | 第11层PConv ms | 全部4层PConv ms |','|---|---:|---:|---:|---:|']
    for b in result['benchmarks']:
        vals=[b['models'][n]['mean_ms'] for n in paths]
        lines.append(f"| {b['size']} | {b['batch']} | "+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines+=['','RTX4060Ti/FP32，GPU合成张量，预热30次，交替3轮，每轮40次。纯前向包含头内部解码和筛选，不包含预处理、读图或外部后处理。',
        '各候选输出形状和有限值检查通过，新增模块反向梯度检查通过。未训练，不能评价精度；新预测值可能影响筛选耗时。',
        '计算量为THOP估算，2 FLOPs/MAC；精度保持与否必须训练后验证。',
        '参考：https://github.com/THU-MIG/RepViT/blob/main/model/repvit.py']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result['models']),flush=True)


if __name__=='__main__':main()
