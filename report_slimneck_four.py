"""Aggregate fresh four-model validation and interleaved batch1/16 timings."""
import csv
import json
from pathlib import Path
from copy import deepcopy
from profile_model_components import ROOT,torch,YOLO,profile
from try_c3k2_ghost import sha

OUT=ROOT/'outputs/slimneck_trained_20261130'
NAMES=['yolo26s','mobilenetv4','pconv','slimneck']

def main():
    torch.set_num_threads(4)
    val=json.loads((OUT/'validation/results.json').read_text())
    rows={r['model']:r for r in val['results']}
    assert set(rows)==set(NAMES)
    costs={}
    for n in NAMES:
        p=Path(rows[n]['weights'])
        model=YOLO(str(p)).model.float().eval().cuda()
        entry=dict(parameters=sum(p.numel() for p in model.parameters()),file_bytes=p.stat().st_size,sha256=sha(p))
        model.fuse(verbose=False)
        with torch.inference_mode():
            ops,_=profile(deepcopy(model),inputs=(torch.zeros(1,3,640,640,device='cuda'),),verbose=False)
        entry['fused_gflops']=2*ops/1e9
        costs[n]=entry
        del model
    speeds={str(b):json.loads((OUT/('batch1_repeat' if b==1 else 'batch16')/'speed.json').read_text()) for b in (1,16)}
    first_speed=json.loads((OUT/'batch1/speed.json').read_text())
    run=ROOT/'runs/obb/exp_mobilenetv4_slimneck_scratch200'
    with (run/'results.csv').open() as f:history=list(csv.DictReader(f))
    best=max(history,key=lambda r:float(r['metrics/mAP50-95(B)']))
    training=dict(epochs=len(history),best_map_epoch=int(best['epoch']),
        best_training_log_map=float(best['metrics/mAP50-95(B)']),hours=float(history[-1]['time'])/3600)
    lines=['# 四模型对比：SlimNeck训练后评估','',
        '全部采用各自200轮训练的best.pt；MobileNetV4使用移除无效layer5的等价副本。',
        '本次重新验证四个模型：6003张图片，640、batch16、FP32、rect=False、conf=0.001、IoU=0.7。',
        '', '| 指标 | YOLO26s | MobileNetV4 | PConv | VoVGSCSP＋GSConv |','|---|---:|---:|---:|---:|']
    for label,key in [('P (%)','metrics/precision(B)'),('R (%)','metrics/recall(B)'),('mAP50 (%)','metrics/mAP50(B)'),('mAP50–95 (%)','metrics/mAP50-95(B)')]:
        lines.append('| '+label+' | '+' | '.join(f"{rows[n]['metrics'][key]*100:.3f}" for n in NAMES)+' |')
    for label,values in [('参数量 (M)',[costs[n]['parameters']/1e6 for n in NAMES]),
        ('融合后GFLOPs',[costs[n]['fused_gflops'] for n in NAMES]),
        ('权重大小 (MB)',[costs[n]['file_bytes']/1e6 for n in NAMES])]:
        lines.append('| '+label+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    for batch,s in speeds.items():
        r={v['model']:v for v in s['results']}
        for label,key in [('ms/张','mean_ms'),('张/秒','fps')]:
            lines.append('| batch='+batch+' '+label+' | '+' | '.join(f"{r[n][key]:.3f}" for n in ('baseline','original','candidate','finetuned'))+' |')
    lines+=['','| 类别AP50–95 (%) | YOLO26s | MobileNetV4 | PConv | SlimNeck |','|---|---:|---:|---:|---:|']
    for i,label in enumerate(('car','truck','bus')):
        lines.append('| '+label+' | '+' | '.join(f"{rows[n]['per_class_map50_95'][i]*100:.3f}" for n in NAMES)+' |')
    lines+=['','测速：RTX4060Ti，FP32，相同512张真实图片；预热30批，四模型交替测试3轮。',
        '速度包含predict预处理、前向、后处理及Python开销，不含读图、切片及跟踪。batch16为吞吐量。',
        '参数为未融合存储参数；计算量按融合后完整640前向、2 FLOPs/MAC估算，未完整计入函数式操作。',
        '本次为训练后模型测评，不与随机权重候选的合成输入前向延迟直接比较。',
        '单张首组测试出现四模型共同的首轮变慢，原始数据保留在batch1；主表采用完整重测batch1_repeat，未选择性删除轮次。',
        'P/R采用验证器选定工作点。单次训练的小幅差异不代表统计显著性。',
        '训练日志的验证环境与本次统一验证不同，日志指标不混入主表。',
        '', 'SlimNeck training: '+json.dumps(training),'', '## 权重路径','']
    lines += [f"- {n}: `{rows[n]['weights']}`" for n in NAMES]
    (OUT/'comparison.json').write_text(json.dumps(dict(validation=val,costs=costs,speed=speeds,training=training,first_batch1_speed=first_speed),indent=2),encoding='utf-8')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':main()
