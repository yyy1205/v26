"""Change candidate matching only; keep calibration reference/timings frozen."""
from pathlib import Path
from prune_mobilenetv4_obb import torch
from mixed_slice.core import read, save
from compare_candidates_full_reference import report
from scene_slice.policy import metrics, choose

out=Path('outputs/selection_iou085_sensitivity');out.mkdir(exist_ok=True)
new=Path('outputs/extended_1440_1600_full_pipeline_100')
old=Path('outputs/full_pipeline_ratio_grid_conf03_100')
p=read(new/'protocol.json');base=read(new/'combined_21_summary.json')
cfg=dict(p['constraints']);cfg['match_iou']=.85
reports={r['scheme']:[] for r in base['rows']}
for i,f in enumerate(p['frames']):
    ref=read(Path('outputs/shifted_reference_trial_100/references')/f'{f:06d}.json')['reliable']
    for name in reports:
        root=new if name in p['schemes'] else old
        pred=read(root/'frames'/f'{f:06d}_{name}.json')['predictions']
        r=report(ref,pred,cfg);r['frame']=f;reports[name].append(r)
    if (i+1)%20==0:print(f'completed {i+1}/100',flush=True)
rows=[]
for row in base['rows']:
    rows.append(dict(row,old_metrics=row['metrics'],metrics=metrics(reports[row['scheme']],cfg)))
selected,reason=choose(rows);best=next(r for r in rows if r['id']==selected)
save(out/'summary.json',{'selected':best['scheme'],'reason':reason,'constraints':cfg,'rows':rows,'notes':['Only candidate match IoU changes from strict >0.8 to >0.85. Reference construction remains >0.8, fixed reference set and calibration timings reused. No validation-set selection or production-config changes.']})
save(out/'per_frame.json',reports)
lines=['# 候选匹配IoU提高至0.85的敏感性分析','',
       '固定原100帧标定集、640双网格参考和原标定耗时。只修改候选与参考的匹配门槛为IoU>0.85，恢复率仍要求≥99%。不使用验证帧重新选型，不修改正式配置。',
       f"选择结果：{best['scheme']}；原因：{reason}",'',
       '|方案|IoU>0.8恢复率%|IoU>0.85恢复率%|0.85达标|标定耗时ms|',
       '|---|---:|---:|---|---:|']
for r in rows:
    line=f"|{r['scheme']}|{100*r['old_metrics']['reference_recovery']:.3f}|{100*r['metrics']['reference_recovery']:.3f}|{r['metrics']['passes']}|{r['mean_seconds']*1000:.2f}|"
    lines.append(line);print(line,flush=True)
(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print('SELECTED',best['scheme'],reason,flush=True)
