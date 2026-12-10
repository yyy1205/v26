"""Audit component payloads of the no-layer5 checkpoint without modifying weights."""
import json
from pathlib import Path
from copy import deepcopy
from profile_model_components import ROOT, torch, YOLO, profile
from ultralytics.nn.tasks import torch_safe_load

PATH=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt'
OUT=ROOT/'outputs/cleaned_component_sizes'


def measure(modules):
    ps={id(p):p for m in modules for p in m.parameters()}
    bs={id(b):b for m in modules for b in m.buffers()}
    return dict(parameters=sum(p.numel() for p in ps.values()),
                parameter_bytes=sum(p.numel()*p.element_size() for p in ps.values()),
                buffer_bytes=sum(b.numel()*b.element_size() for b in bs.values()),
                parameter_dtypes=sorted({str(p.dtype) for p in ps.values()}))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ckpt,_=torch_safe_load(str(PATH))
    raw=ckpt.get('ema') or ckpt['model']
    groups={'backbone':list(raw.model[:4]),'neck':list(raw.model[4:18]),'head':[raw.model[18]]}
    result=dict(weights=str(PATH),file_bytes=PATH.stat().st_size,
                notes=['MB uses 1,000,000 bytes. Parameter payload excludes buffers and serialization metadata.',
                       'Raw checkpoint is measured in its actual stored dtype; runtime FP32 payload is separate.',
                       'Inference FLOPs use standard model.fuse() and THOP, 2 FLOPs per MAC; functional ops incompletely counted.',
                       'No new speed test; previous exact-output and alternating speed tests showed unchanged execution.'],
                stored_total=measure([raw]),stored_groups={k:measure(v) for k,v in groups.items()},
                backbone_stages={k:measure([m]) for k,m in raw.model[0].backbone.named_children() if isinstance(m,torch.nn.Module)},
                neck_layers={str(i):dict(type=type(raw.model[i]).__name__,**measure([raw.model[i]])) for i in range(4,18)},
                head_branches={k:measure([m]) for k,m in raw.model[18].named_children()})
    assert result['stored_total']['parameters']==1928880
    assert sum(v['parameters'] for v in result['stored_groups'].values())==1928880
    model=YOLO(str(PATH)).model.float().eval().cuda()
    model.fuse(verbose=False)
    probe=deepcopy(model)
    with torch.inference_mode():
        macs,_,tree=profile(probe,inputs=(torch.zeros(1,3,640,640,device='cuda'),),verbose=False,ret_layer_info=True)
    layer_tree=tree['model'][2]
    result['inference_gflops']=2*macs/1e9
    result['inference_groups']={}
    for k,ids in dict(backbone=range(4),neck=range(4,18),head=range(18,19)).items():
        result['inference_groups'][k]=dict(**measure([model.model[i] for i in ids]),
            gflops=sum(2*layer_tree[str(i)][0]/1e9 for i in ids))
    for k,v in result['backbone_stages'].items():
        v['gflops']=2*layer_tree['0'][2]['backbone'][2][k][0]/1e9
    for k,v in result['neck_layers'].items():
        v['gflops']=2*layer_tree[k][0]/1e9
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# 清理layer5后各部分大小与计算量','',
        '对象：200轮MobileNetV4轻量化模型的独立no_layer5副本。没有修改任何模型。',
        '参数权重大小按文件实际FP16张量计算，不包含BN缓冲区、序列化结构和元数据；因此不能直接相加等于.pt文件大小。MB采用十进制。','',
        '| 部分 | 保存参数量 | 参数占比 | FP16权重MB | 标准推理参数量 | 推理GFLOPs（640） |',
        '|---|---:|---:|---:|---:|---:|']
    for k,v in result['stored_groups'].items():
        inf=result['inference_groups'][k]
        lines.append(f"| {k} | {v['parameters']:,} | {100*v['parameters']/1928880:.2f}% | {v['parameter_bytes']/1e6:.6f} | {inf['parameters']:,} | {inf['gflops']:.6f} |")
    lines+=['','## 主干阶段','', '| 阶段 | 参数量 | FP16权重MB | GFLOPs |', '|---|---:|---:|---:|']
    for k,v in result['backbone_stages'].items():
        lines.append(f"| {k} | {v['parameters']:,} | {v['parameter_bytes']/1e6:.6f} | {v['gflops']:.6f} |")
    lines+=['','## 颈部逐层','', '| 层 | 类型 | 参数量 | GFLOPs |', '|---|---|---:|---:|']
    for k,v in result['neck_layers'].items():
        lines.append(f"| {k} | {v['type']} | {v['parameters']:,} | {v['gflops']:.6f} |")
    lines+=['','## 解释与下一步','',
        '原始副本参数1.928880 M，FP16参数净载荷3.857760 MB；实际文件4.445867 MB。标准融合后的推理参数1.790408 M。',
        '推理时one2many分支被移除，因此原始头参数和推理头参数不同。BN融合也改变部分参数数量。',
        '主干layer4是最大的存储压缩候选；layer3的计算量更高。需要通过精度敏感性试验确定可压缩幅度。',
        '颈部第11层参数少但计算较高；第15/17层参数较多，但较低分辨率使其计算开销较低。不能只按参数量定位速度瓶颈。',
        '固定当前切分与P3/P4/P5输出，优先比较主干layer3/layer4内部通道的分阶段压缩；如主要目标为batch1低延迟，再评估颈部高分辨率模块。',
        '既有测速显示batch16主干占主要时间；未使用layer5清理不带来推理提速。具体结构调整仍需同条件训练和精度评估。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
