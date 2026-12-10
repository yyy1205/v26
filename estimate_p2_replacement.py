"""Structural FLOPs estimates only; no training and no checkpoint mutation."""
import json
from copy import deepcopy
from pathlib import Path
import yaml
from profile_model_components import ROOT, torch, YOLO, profile

OUT=ROOT/'outputs/p2_replacement_estimate'


def config(width):
    return dict(nc=3,end2end=True,reg_max=1,
        backbone=[[-1,1,'MobileNetV4Backbone',['small',[32,64,96,128]]],
                  [0,1,'Index',[32,0]],[0,1,'Index',[64,1]],
                  [0,1,'Index',[96,2]],[0,1,'Index',[128,3]]],
        head=[[4,1,'SPPF',[128,5,3,True]],[-1,1,'C2PSA',[128]],
              [-1,1,'nn.Upsample',[None,2,'nearest']],[[-1,3],1,'Concat',[1]],[-1,1,'C3k2',[96,True]],
              [-1,1,'nn.Upsample',[None,2,'nearest']],[[-1,2],1,'Concat',[1]],[-1,1,'C3k2',[64,True]],
              [-1,1,'nn.Upsample',[None,2,'nearest']],[[-1,1],1,'Concat',[1]],[-1,1,'C3k2',[width,True]],
              [-1,1,'Conv',[64,3,2]],[[-1,12],1,'Concat',[1]],[-1,1,'C3k2',[64,True]],
              [-1,1,'Conv',[96,3,2]],[[-1,9],1,'Concat',[1]],[-1,1,'C3k2',[96,True]],
              [[15,18,21],1,'OBB26',['nc',1]]])


def count(model,size,backbone_end):
    probe=deepcopy(model).cuda().eval()
    x=torch.zeros(1,3,size,size,device='cuda')
    with torch.inference_mode():
        ops,_,tree=profile(probe,inputs=(x,),verbose=False,ret_layer_info=True)
    groups={k:dict(parameters=0,gflops=0.) for k in ('backbone','neck','head')}
    for i,m in enumerate(model.model):
        g='backbone' if i<=backbone_end else 'head' if i==len(model.model)-1 else 'neck'
        groups[g]['parameters']+=sum(p.numel() for p in m.parameters())
        groups[g]['gflops']+=2*tree['model'][2][str(i)][0]/1e9
    assert abs(sum(g['gflops'] for g in groups.values())-2*ops/1e9)<1e-6
    return dict(size=size,gflops=2*ops/1e9,groups=groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models={'baseline_P345':(YOLO(str(ROOT/'runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt')).model,3)}
    for width in (32,64):
        path=OUT/f'mobilenetv4-p234-c{width}.yaml'
        path.write_text(yaml.safe_dump(config(width),sort_keys=False),encoding='utf-8')
        models[f'P234_P2width{width}']=(YOLO(str(path),task='obb').model,4)
    data=dict(notes=['Untrained structural candidates; P5 backbone/deep top-down fusion retained.',
                     'Remove bottom-up P5 prediction path; add P2 fusion and bottom-up P3/P4 paths.',
                     'P2 width also changes automatic detection-head hidden widths in this implementation.',
                     'Parameters include inactive backbone.layer5 equally in all variants.',
                     'THOP estimates: 2 FLOPs per MAC; functional operations not exhaustively counted.',
                     'No accuracy or speed conclusions from this estimate.'],models={})
    for name,(model,end) in models.items():
        model=model.float().eval().cuda()
        strides=model.model[-1].stride.tolist()
        assert strides==([8.,16.,32.] if name=='baseline_P345' else [4.,8.,16.])
        item=dict(strides=strides,stored_parameters=sum(p.numel() for p in model.parameters()),
                  unfused_640=count(model,640,end))
        model.fuse(verbose=False)
        item['fused_parameters']=sum(p.numel() for p in model.parameters())
        item['fused_profiles']=[count(model,size,end) for size in (640,960,1280)]
        data['models'][name]=item
        print(json.dumps({name:item}),flush=True)
    (OUT/'results.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    lines=['# P5预测替换为P2的结构开销估算','',
        '保留主干P5和深层自顶向下融合；删除原底部P5预测路径，增加P2融合与P2→P3→P4路径。候选结构未训练。',
        'P2通道数分别为32或64；其选择还会改变当前实现自动生成的检测头内部宽度，因此两者不只是一个输出张量大小的差异。','',
        '| 结构 | 保存参数M | 未融合GFLOPs 640 | 融合GFLOPs 640 | 融合GFLOPs 960 | 融合GFLOPs 1280 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,m in data['models'].items():
        f=[p['gflops'] for p in m['fused_profiles']]
        lines.append(f"| {name} | {m['stored_parameters']/1e6:.6f} | {m['unfused_640']['gflops']:.6f} | {f[0]:.6f} | {f[1]:.6f} | {f[2]:.6f} |")
    lines+=['','所有方案参数量均含同样的未使用layer5，不能将其清理收益算作P2结构收益。',
        'THOP按2 FLOPs/MAC估算，未完整计算函数式注意力、解码和排序开销。融合口径使用项目标准model.fuse()。',
        '估算不能证明精度改善、FPS变化或显存开销。新增结构的权重是随机初始化，原模型及其权重未修改。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
