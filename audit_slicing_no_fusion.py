# -*- coding: utf-8 -*-
from collections import Counter
from pathlib import Path
from evaluate_slicing_gt import load_gt
from mixed_slice.core import read,save
from mixed_slice.roi import ROI
from audit_slicing_detection_errors import matrix,human_pairs,audit

out=Path('outputs/slicing_no_fusion_20261204')
q=read(out/'protocol.json');roi=ROI(q['config']['roi'],5120,2700);gt=load_gt(set(q['frames']),roi)
counts={name:Counter() for name in q['arms']}
for f in q['frames']:
    for name in q['arms']:
        entry=read(out/'frames'/f'{f:06d}_{name}.json');pred=entry['predictions'];mat=matrix(pred,gt[f]);pairs=human_pairs(pred,gt[f],mat)
        assert len(pairs)==sum(row[0] for row in entry['tp'])
        pt,_,_=audit(pred,gt[f],mat,pairs);counts[name].update(pt.values())
save(out/'fp_breakdown.json',counts)
rows=read(out/'summary.json');full=read('outputs/slicing_visualization_20261204/summary.json')
lines=['','## 与完整后处理的对照','', '|方案|处理|P/%|R/%|F1/%|FP|FN|','|---|---|---:|---:|---:|---:|---:|']
for name in q['arms']:
    for tag,rr in [('无应用层后处理',rows),('完整后处理',full)]:
        r=next(x for x in rr if x['scheme']==name);p='—' if r['TP']+r['FP']==0 else f"{100*r['P']:.3f}"
        lines.append(f"|{name}|{tag}|{p}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['FP']}|{r['FN']}|")
lines+=['','无后处理FP分解：同类IoU≥0.5且因一对一匹配未分配到GT的预测记为重复框；其余不能一概称为背景误检，还包括定位偏差和类别错误。']
for name,c in counts.items():lines.append(f"- {name}：{dict(c)}")
lines+=['','模型及检测头end2end=True；推理接口走阈值筛选分支，不执行常规NMS。保留网络解码/top-k、conf=0.3、坐标还原、ROI中心过滤。','', '可视化继续使用同一组代表帧635、1741、3030；所有图片标题中的所选配置均指原对数评分规则。']
p=out/'REPORT.md';p.write_text(p.read_text(encoding='utf-8')+'\n'.join(lines),encoding='utf-8')
print(dict(counts))
