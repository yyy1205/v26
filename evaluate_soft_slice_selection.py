"""Select on calibration reference only; audit existing holdout separately."""
from pathlib import Path
import argparse
import math
import numpy as np
from prune_mobilenetv4_obb import torch
from mixed_slice.core import read,save
from audit_slicing_detection_errors import matrix
from scene_slice.soft_selection import soft_mass,utility

OUT=Path('outputs/soft_reference_selection_lambda05')
NEW=Path('outputs/extended_1440_1600_full_pipeline_100')
OLD=Path('outputs/full_pipeline_ratio_grid_conf03_100')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full-iou',type=float,default=.8)
    parser.add_argument('--out',default=str(OUT))
    args=parser.parse_args()
    out=Path(args.out)
    if args.full_iou!=.8 and out==OUT:
        raise ValueError('Use a separate --out for changed matching settings')
    # Guard the scientifically important cases: duplicate, wrong class, boundary and partial credit.
    assert soft_mass([[1.,1.]],[0],[0,0])==1.
    assert soft_mass([[1.]],[0],[1])==0.
    assert soft_mass([[.5]],[0],[0])==0.
    assert abs(soft_mass([[.65]],[0],[0])-.5)<1e-12
    assert soft_mass(np.zeros((0,1)),[],[0])==0.
    assert abs(utility(99.,1.,2.)-99.5)<1e-12
    assert .5<args.full_iou<=1.
    assert abs(soft_mass([[(.5+args.full_iou)/2]],[0],[0],full=args.full_iou)-.5)<1e-12
    out.mkdir(exist_ok=True)
    p=read(NEW/'protocol.json');base=read(NEW/'combined_21_summary.json')
    oldp=read(OLD/'protocol.json');schemes=dict(oldp['schemes']);schemes.update(p['schemes'])
    settings={'lambda':.5,'soft_iou_low':.5,'soft_iou_full':args.full_iou,'reference':'frozen_shifted_consensus_640_built_at_strict_iou08',
              'quality':'100 * 2 * total_soft_matching_mass / (total_reference_count + total_candidate_count)',
              'objective':'quality_percent - lambda * log2(candidate_seconds / reference_seconds)',
              'hard_reference_recovery_gate':False,'timing_reference':'L640_R25','selection_frames':p['frames'],
              'notes':['One-to-one class-aware maximum-total-soft-weight assignment. Aggregate counts across calibration frames.',
                       'No GT or validation results used in selection. Existing calibration timings reused, including 13 earlier timing rows.',
                       'All 21 schemes including baseline eligible. Original hard-gate selected artifact preserved.',
                       'Existing validation set has been examined before rule proposal: this is a post-development comparison, not fresh blind validation.']}
    save(out/'protocol.json',settings)
    per={r['scheme']:[] for r in base['rows']}
    for k,f in enumerate(p['frames']):
        ref=read(Path('outputs/shifted_reference_trial_100/references')/f'{f:06d}.json')['reliable']
        for name in per:
            root=NEW if name in p['schemes'] else OLD
            pred=read(root/'frames'/f'{f:06d}_{name}.json')['predictions']
            mass=soft_mass(matrix(ref,pred),[d['cls'] for d in ref],[d['cls'] for d in pred],full=args.full_iou)
            per[name].append({'frame':f,'reference_count':len(ref),'candidate_count':len(pred),'soft_mass':mass})
        if (k+1)%20==0:print(f'calibration {k+1}/100',flush=True)
    tref=next(r['mean_seconds'] for r in base['rows'] if r['scheme']=='L640_R25')
    rows=[]
    for r in base['rows']:
        records=per[r['scheme']];nr=sum(x['reference_count'] for x in records);nc=sum(x['candidate_count'] for x in records);m=sum(x['soft_mass'] for x in records)
        q=200*m/(nr+nc)
        rows.append({'scheme':r['scheme'],'reference_count':nr,'candidate_count':nc,'soft_mass':m,'soft_F1_percent':q,
                     'mean_ms':1000*r['mean_seconds'],'score':utility(q,r['mean_seconds'],tref), 'timing_source':r['timing_source']})
    ranking=sorted(rows,key=lambda r:(-r['score'],r['mean_ms'],r['scheme']))
    selected=ranking[0]['scheme']
    save(out/'selected.json',{'scheme':selected,'windows':schemes[selected],'config':p['config'],'rule':settings,'selected_before_validation_audit':True})
    # Only after freezing the calibration selection, read existing held-out GT outcomes.
    val=read('outputs/all21_temporal_validation_100/summary.json')
    assert not set(val['frames'])&set(p['frames'])
    vtref=next(r['mean_ms'] for r in val['rows'] if r['scheme']=='L640_R25')
    validation=[dict(r,GT_utility=utility(100*r['F1'],r['mean_ms'],vtref)) for r in val['rows']]
    sensitivities=[]
    for w in [.25,.5,1.]:
        s=max(rows,key=lambda r:utility(r['soft_F1_percent'],r['mean_ms']/1000,tref,w))
        sensitivities.append({'lambda':w,'selected':s['scheme'],'score':utility(s['soft_F1_percent'],s['mean_ms']/1000,tref,w)})
    result={'selected':selected,'calibration_ranking':ranking,'validation_rows':validation,'lambda_sensitivity_not_used_for_tuning':sensitivities}
    save(out/'summary.json',result);save(out/'per_frame.json',per)
    lines=['# 软匹配F1与速度综合选择','',f'固定λ=0.5，标定选择：**{selected}**。',
           f'软匹配权重：IoU≤0.5得0，0.5至{args.full_iou}线性增长，IoU≥{args.full_iou}得1；同类一对一匹配最大化总权重。',
           'Q=100×2M/(参考总数+候选总数)；S=Q−0.5log₂(T/T640)。不再使用99%参考恢复率硬门槛。',
           '候选分数使用参考一致性，不是真实精度；参考遗漏的真实目标也可能受到惩罚。','',
           '|方案|软匹配F1%|标定ms|综合分数|','|---|---:|---:|---:|']
    for r in ranking:lines.append(f"|{r['scheme']}|{r['soft_F1_percent']:.4f}|{r['mean_ms']:.2f}|{r['score']:.4f}|")
    lines+=['','## 已有时间隔离验证集的人工标注对比','',
            '这批验证结果在规则提出前已被查看，因此是新规则的事后对比，不是全新盲测。无重新推理，复用同配置全部21组检测和统一测速。',
            '|方案|P%|R%|F1%|FP|FN|ms/原图|原图/s|GT综合分数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in validation:lines.append(f"|{r['scheme']}|{100*r['P']:.3f}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['FP']}|{r['FN']}|{r['mean_ms']:.2f}|{r['fps']:.2f}|{r['GT_utility']:.4f}|")
    lines+=['','人工标注P/R/F1采用同类旋转框IoU≥0.5；GT综合分数仅用于审计，不参与选择。原硬门槛方案和正式跟踪配置未覆盖。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('SELECTED',selected,flush=True)
    print('CALIBRATION TOP',ranking[:5],flush=True)
    print('VALIDATION SELECTED',next(r for r in validation if r['scheme']==selected),flush=True)
    print('VALIDATION BEST GT UTILITY',max(validation,key=lambda r:r['GT_utility']),flush=True)
    print('SENSITIVITY',sensitivities,flush=True)

if __name__=='__main__':main()
