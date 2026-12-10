import json
from pathlib import Path

out=Path(__file__).resolve().parent/'outputs/dwconv_revalidation_batch16'
d=json.loads((out/'results.json').read_text(encoding='utf-8'))
assert len(d['results'])==2
lines=['# DWConv完整验证集复测','',
       '6003张验证图像；batch=16（最后一批3张）；640×640；rect=False；FP32；conf=0.001；iou=0.7。两模型同条件重新验证，无训练。',
       'P/R来自验证器选取的工作点，不是固定conf=0.3的P/R。mAP覆盖置信度曲线。','',
       '| 模型 | P % | R % | mAP50 % | mAP50–95 % | 检测ms/图 | 检测吞吐量图/秒 |',
       '|---|---:|---:|---:|---:|---:|---:|']
for r in d['results']:
    m=r['metrics']
    values=[100*m[k] for k in ['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']]
    lines.append(f"| {r['model']} | "+' | '.join(f'{v:.3f}' for v in values)+f" | {r['detection_ms_per_image']:.3f} | {r['detection_throughput_images_s']:.1f} |")
lines+=['','## 分类别结果','',
        '| 模型 | 类别 | P % | R % | mAP50 % | mAP50–95 % |',
        '|---|---|---:|---:|---:|---:|']
for r in d['results']:
    for j,c in enumerate(r['per_class_indices']):
        vals=[100*r[k][j] for k in ['per_class_precision','per_class_recall','per_class_map50','per_class_map50_95']]
        lines.append(f"| {r['model']} | {d['class_names'][str(c)]} | "+' | '.join(f'{v:.3f}' for v in vals)+' |')
lines+=['','## 口径说明','',
        '使用已训练DWConv权重exp_yolo26_mobilenetv4_dwdown/weights/best.pt，与200轮MobileNetV4模型比较。',
        '精度与速度来自同一次验证。速度仅累计预处理、推理和后处理计时，不含磁盘加载、指标计算和模型预热，不代表整图切片或跟踪系统FPS。',
        '每模型一次完整验证；速度差异需结合多轮交替测速判断，不能仅据本次速度认定稳定提升。',
        '当前验证口径与历史训练日志不同，不能混用旧日志数值。没有评估独立外部测试集。',
        '基线使用原始200轮权重；清理layer5的副本已验证输出等价，因此清理不应改变检测指标。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(d['results'],indent=2))
