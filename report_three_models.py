"""Aggregate three trained detectors under common evaluation conditions."""
import json
from copy import deepcopy
from pathlib import Path
from profile_model_components import ROOT, torch, YOLO, profile

OUT=ROOT/'outputs/three_models_20261127'

def main():
    torch.set_num_threads(4)
    prior=json.loads((ROOT/'outputs/pconv_trained_20261127/comparison.json').read_text())
    original=json.loads((OUT/'validation_yolo26/results.json').read_text())
    assert original['image_manifest_sha256']==prior['validation']['image_manifest_sha256']
    vals={'yolo26s':original['results'][0],**{r['model']:r for r in prior['validation']['results']}}
    cost=dict(prior['costs'])
    path=Path(vals['yolo26s']['weights'])
    m=YOLO(str(path)).model.float().eval().cuda()
    cost['yolo26s']={'file_bytes':path.stat().st_size}
    for mode in ('unfused','fused'):
        if mode=='fused':m.fuse(verbose=False)
        with torch.inference_mode():
            ops,_=profile(deepcopy(m),inputs=(torch.zeros(1,3,640,640,device='cuda'),),verbose=False)
        cost['yolo26s'][mode]={'parameters':sum(p.numel() for p in m.parameters()),'gflops':2*ops/1e9}
    speeds={str(b):json.loads((OUT/f'batch{b}/speed.json').read_text()) for b in (1,16)}
    names=['yolo26s','mobilenetv4','pconv']
    lines=['# 三种检测模型对比','',
        '权重：各自200轮训练的best.pt。原始模型为YOLO26s-OBB。',
        '精度：同一验证集6003张，640输入、batch=16、FP32、rect=False、conf=0.001、IoU=0.7。',
        'MobileNetV4采用删除未参与前向计算的layer5后的等价副本。',
        '','| 指标 | YOLO26s-OBB | MobileNetV4 | MobileNetV4 + FasterBlock/PConv |',
        '|---|---:|---:|---:|']
    for label,key in [('精确率 P (%)','metrics/precision(B)'),('召回率 R (%)','metrics/recall(B)'),
        ('mAP50 (%)','metrics/mAP50(B)'),('mAP50–95 (%)','metrics/mAP50-95(B)')]:
        lines.append('| '+label+' | '+' | '.join(f"{vals[n]['metrics'][key]*100:.3f}" for n in names)+' |')
    for label,values in [('存储参数量 (M)',[cost[n]['unfused']['parameters']/1e6 for n in names]),
        ('部署融合后计算量 (GFLOPs)',[cost[n]['fused']['gflops'] for n in names]),
        ('权重文件 (MB)',[cost[n]['file_bytes']/1e6 for n in names])]:
        lines.append('| '+label+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    for batch,s in speeds.items():
        r={v['model']:v for v in s['results']}
        for label,key in [('耗时 (ms/张)','mean_ms'),('吞吐量 (张/秒)','fps')]:
            lines.append('| batch='+batch+' '+label+' | '+' | '.join(f"{r[n][key]:.3f}" for n in ('baseline','original','candidate'))+' |')
    lines+=['','| 各类mAP50–95 (%) | YOLO26s-OBB | MobileNetV4 | PConv |','|---|---:|---:|---:|']
    for i,label in enumerate(('car','truck','bus')):
        lines.append('| '+label+' | '+' | '.join(f"{vals[n]['per_class_map50_95'][i]*100:.3f}" for n in names)+' |')
    lines+=['','测速：RTX 4060 Ti，FP32，640输入，同一组512张真实图片，预热30批，三个模型交替测试3轮。',
        '耗时包含预处理、前向、后处理和Python调用，排除读图解码、切片与跟踪；batch吞吐量不等于整幅视频FPS。',
        '计算量按2 FLOPs/MAC估算，未覆盖所有函数式操作；参数量采用保存模型未融合口径。',
        'P/R为验证器选定工作点。每种结构只有一次训练，不将小幅差异解释为稳定提升。',
        '当前对比不证明原始YOLO26与其余模型的预训练来源完全相同；需另行核查训练来源才能用于严格结构消融。',
        '', '## 权重路径','']
    lines += [f"- {n}: `{vals[n]['weights']}`" for n in names]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'comparison.json').write_text(json.dumps(dict(validation=vals,costs=cost,speed=speeds),indent=2),encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':main()
