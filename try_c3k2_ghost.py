"""Isolated Ghost bottleneck candidate: cost/latency screening only, not training."""
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
from profile_model_components import ROOT, torch, YOLO, profile, stats
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.nn.modules.block import C3k2, C3k, Bottleneck, GhostBottleneck

SOURCE=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt'
ORIGINAL=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt'
OUT=ROOT/'outputs/c3k2_ghost_candidate'
DEST=OUT/'candidate_untrained.pt'
LAYERS=(8,11,14,17)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def tensors(v):
    if isinstance(v,torch.Tensor):yield v
    elif isinstance(v,dict):
        for x in v.values():yield from tensors(x)
    elif isinstance(v,(list,tuple)):
        for x in v:yield from tensors(x)


def build():
    if DEST.exists():raise FileExistsError(DEST)
    ckpt,_=torch_safe_load(str(SOURCE))
    assert ckpt.get('ema') is None
    model=ckpt['model']
    originals={k:v.clone() for k,v in model.state_dict().items()}
    torch.manual_seed(42)
    records=[]
    for i in LAYERS:
        outer=model.model[i]
        assert isinstance(outer,C3k2)
        for j,inner in enumerate(outer.m):
            assert isinstance(inner,C3k)
            for k,old in enumerate(inner.m):
                assert isinstance(old,Bottleneck)
                c1=old.cv1.conv.in_channels
                c2=old.cv2.conv.out_channels
                assert c1==c2 and c2%4==0
                new=GhostBottleneck(c1,c2,k=3,s=1).half()
                prefix=f'model.{i}.m.{j}.m.{k}.'
                records.append(dict(prefix=prefix,channels=c1,
                    before_parameters=sum(p.numel() for p in old.parameters()),
                    after_parameters=sum(p.numel() for p in new.parameters())))
                inner.m[k]=new
        outer.np=sum(p.numel() for p in outer.parameters())
    assert len(records)==8
    for k,v in model.state_dict().items():
        if not any(k.startswith(r['prefix']) for r in records):
            assert k in originals and torch.equal(v,originals[k]),k
    ckpt['optimizer']=None
    ckpt['epoch']=-1
    ckpt['best_fitness']=None
    ckpt['train_metrics']=None
    ckpt['train_results']=None
    ckpt['candidate_design']=dict(status='UNTRAINED_REPLACEMENT_MODULES',source=str(SOURCE),replacements=records,
        warning='Original YAML reconstructs ordinary Bottlenecks. Training must use this surgery or a topology-preserving trainer.')
    with DEST.open('xb') as f:torch.save(ckpt,f)
    return records


def costs(model):
    probe=deepcopy(model)
    with torch.inference_mode():
        ops,_,tree=profile(probe,inputs=(torch.zeros(1,3,640,640,device='cuda'),),verbose=False,ret_layer_info=True)
    layers=tree['model'][2]
    return dict(parameters=sum(p.numel() for p in model.parameters()),gflops=2*ops/1e9,
        target_layers={str(i):dict(parameters=sum(p.numel() for p in model.model[i].parameters()),
                                  gflops=2*layers[str(i)][0]/1e9) for i in LAYERS})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={str(p):sha(p) for p in (SOURCE,ORIGINAL)}
    replacements=build()
    models={n:YOLO(str(p)).model.float().eval().cuda() for n,p in [('baseline',SOURCE),('ghost',DEST)]}
    result=dict(source=str(SOURCE),candidate=str(DEST),training_performed=False,replacements=replacements,
        device=torch.cuda.get_device_name(),precision='FP32',warmup=30,rounds=3,iterations_per_round=40,
        notes=['Only inner Bottleneck -> built-in GhostBottleneck; C3k2/C3k outer topology retained.',
               'Ghost replacements randomly initialized; accuracy and predictions are not comparable before training.',
               'Latency measures network forward only, with on-device synthetic inputs; includes head decode/topk.',
               'No image preprocessing, IO, slicing, external postprocessing or tracking.',
               'THOP uses 2 FLOPs/MAC, excludes some functional operations.'],models={},benchmarks=[])
    for n,m in models.items():
        result['models'][n]=dict(unfused=costs(m),file_bytes=(SOURCE if n=='baseline' else DEST).stat().st_size)
        m.fuse(verbose=False)
        result['models'][n]['fused']=costs(m)
    with torch.inference_mode():
        for size,batch in ((640,1),(640,16),(960,1),(1280,1)):
            torch.manual_seed(42)
            x=torch.rand(batch,3,size,size,device='cuda')
            for m in models.values():
                for _ in range(30):m(x)
            torch.cuda.synchronize()
            outputs={n:list(tensors(m(x))) for n,m in models.items()}
            assert [v.shape for v in outputs['baseline']]==[v.shape for v in outputs['ghost']]
            assert all(torch.isfinite(v).all() for v in outputs['ghost'])
            # Each chunk alternates order, limiting thermal/time drift.
            samples={n:[] for n in models}
            round_means={n:[] for n in models}
            for r in range(3):
                for chunk in range(4):
                    order=['baseline','ghost'] if (r+chunk)%2==0 else ['ghost','baseline']
                    for n in order:
                        for _ in range(10):
                            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            start.record(); models[n](x); end.record(); end.synchronize()
                            samples[n].append(start.elapsed_time(end))
                for n in models:round_means[n].append(sum(samples[n][-40:])/40)
            row=dict(size=size,batch=batch,models={n:dict(**stats(v),round_mean_ms=round_means[n]) for n,v in samples.items()})
            result['benchmarks'].append(row)
            print(json.dumps(row),flush=True)
    result['input_weights_unchanged']=all(sha(Path(p))==h for p,h in hashes.items())
    assert result['input_weights_unchanged']
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# C3k2-Ghost结构候选筛查','',
        '未训练候选：保留4处C3k2及内部C3k外部结构，仅将8个Bottleneck换为项目内置GhostBottleneck。',
        '基线为清理layer5后的200轮轻量模型。其余权重逐项验证未变，原始和清理版输入文件SHA256均未变化。',
        '新增Ghost模块随机初始化；结果只用于开销筛选，不能用于精度结论。','',
        '| 模型 | 保存参数M | 文件MB | 原始GFLOPs | 标准推理GFLOPs |',
        '|---|---:|---:|---:|---:|']
    for n,m in result['models'].items():
        lines.append(f"| {n} | {m['unfused']['parameters']/1e6:.6f} | {m['file_bytes']/1e6:.6f} | {m['unfused']['gflops']:.6f} | {m['fused']['gflops']:.6f} |")
    lines+=['','## 纯网络前向CUDA耗时','',
        '| 输入 | batch | 基线均值ms | Ghost均值ms | 基线每轮均值 | Ghost每轮均值 |',
        '|---|---:|---:|---:|---|---|']
    for b in result['benchmarks']:
        v=b['models']; lines.append(f"| {b['size']} | {b['batch']} | {v['baseline']['mean_ms']:.3f} | {v['ghost']['mean_ms']:.3f} | {v['baseline']['round_mean_ms']} | {v['ghost']['round_mean_ms']} |")
    lines+=['','FP32，预热30次，3轮×40次，交替顺序。输入为GPU合成张量；含检测头内部解码/筛选，不含读图、预处理、切片及外部后处理。',
        'THOP估算，部分函数式运算未计入。候选的随机输出可能影响解码/筛选耗时，测速只作初筛。',
        'candidate_untrained.pt仅供结构试验，不是训练后的best权重。直接从原YAML训练会恢复普通Bottleneck；后续训练须保留当前修改拓扑。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result['models']),flush=True)


if __name__=='__main__':main()
