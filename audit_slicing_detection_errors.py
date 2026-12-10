"""Audit cached detections against human GT and explain reference-recovery failures."""
from collections import Counter
from pathlib import Path
import numpy as np
import cv2
from evaluate_slicing_gt import load_gt
from mixed_slice.roi import ROI
from mixed_slice.core import read, save, assignment

ROOT=Path('outputs/full_pipeline_ratio_grid_conf03_100')
OUT=Path('outputs/slicing_detection_error_audit_100')


def matrix(a,b):
    def poly(d):
        x,y,w,h,r=map(float,d['xywhr']);return cv2.boxPoints(((x,y),(w,h),float(np.degrees(r))))
    pa=[poly(d) for d in a];pb=[poly(d) for d in b];out=np.zeros((len(a),len(b)))
    if not pa or not pb:return out
    aa,bb=np.array(pa),np.array(pb)
    possible=np.all(aa.max(1)[:,None]>bb.min(1)[None],axis=2)&np.all(bb.max(1)[None]>aa.min(1)[:,None],axis=2)
    for i,j in zip(*np.where(possible)):
        inter=max(0.,cv2.intersectConvexConvex(pa[i],pb[j])[0]);union=abs(cv2.contourArea(pa[i]))+abs(cv2.contourArea(pb[j]))-inter
        out[i,j]=min(1.,inter/max(1e-9,union))
    return out


def human_pairs(pred,gt,mat):
    used=set();pairs={}
    for i,d in enumerate(pred):
        options=[j for j in np.where(mat[i]>=.5)[0] if j not in used and d['cls']==gt[j]['cls']]
        if options:
            j=max(options,key=lambda j:mat[i,j]);pairs[i]=j;used.add(j)
    return pairs


def audit(pred,gt,mat,pairs):
    fp=[i for i in range(len(pred)) if i not in pairs];fn=[j for j in range(len(gt)) if j not in pairs.values()]
    residual=mat[np.ix_(fp,fn)]
    valid=residual>=.5
    if fp and fn:valid&=np.array([pred[i]['cls'] for i in fp])[:,None]!=np.array([gt[j]['cls'] for j in fn])[None]
    wrong=[(fp[i],fn[j]) for i,j in assignment(residual,valid)]
    wrongp={i for i,j in wrong};wrongg={j for i,j in wrong};p_types={};g_types={}
    for i in fp:
        same=[j for j,g in enumerate(gt) if g['cls']==pred[i]['cls']]
        best=max((mat[i,j] for j in same),default=0.)
        if i in wrongp:kind='wrong_class'
        elif best>=.5:kind='duplicate_same_class'
        elif len(gt) and mat[i].max()>=.5:kind='overlap_other_class_already_accounted'
        elif len(gt) and mat[i].max()>=.1:kind='localization_or_fragment_iou01_05'
        else:kind='weak_or_no_gt_overlap'
        p_types[i]=kind
    for j in fn:
        same=[i for i,d in enumerate(pred) if d['cls']==gt[j]['cls']]
        best=max((mat[i,j] for i in same),default=0.)
        if j in wrongg:kind='wrong_class'
        elif best>=.5:kind='one_to_one_competition'
        elif best>=.1:kind='same_class_low_iou01_05'
        elif len(pred) and mat[:,j].max()>=.1:kind='other_class_overlap'
        else:kind='weak_or_no_detection_overlap'
        g_types[j]=kind
    return p_types,g_types,wrong


def main():
    q=read(ROOT/'protocol.json');roi=ROI(q['config']['roi'],5120,2700);gt=load_gt(set(q['frames']),roi)
    summary={name:{'totals':Counter(),'fp_types':Counter(),'fn_types':Counter(),'reference_failures':Counter(),'classes':{str(c):Counter() for c in range(3)},'examples':[]} for name in q['schemes']}
    per_frame=[]
    for order,f in enumerate(q['frames']):
        targets=gt[f];ref=read(ROOT/'frames'/f'{f:06d}_L640_R25.json')['predictions'];rm=matrix(ref,targets);rp=human_pairs(ref,targets,rm)
        for name in q['schemes']:
            entry=read(ROOT/'frames'/f'{f:06d}_{name}.json');pred=entry['predictions'];mat=rm if name=='L640_R25' else matrix(pred,targets)
            pairs=human_pairs(pred,targets,mat);assert len(pairs)==sum(row[0] for row in entry['tp'])
            pt,gt_types,wrong=audit(pred,targets,mat,pairs);s=summary[name]
            s['totals'].update({'GT':len(targets),'TP':len(pairs),'FP':len(pt),'FN':len(gt_types)})
            s['fp_types'].update(pt.values());s['fn_types'].update(gt_types.values())
            for j,g in enumerate(targets):s['classes'][str(g['cls'])].update({'GT':1,'TP':int(j in pairs.values()),'FN':int(j not in pairs.values())})
            for i in pt:s['classes'][str(pred[i]['cls'])].update({'FP':1})
            cm=matrix(ref,pred);valid=cm> .8
            if len(ref) and len(pred):valid&=np.array([d['cls'] for d in ref])[:,None]==np.array([d['cls'] for d in pred])[None]
            matched=assignment(cm,valid);recovered={i for i,j in matched};inv={g:i for i,g in pairs.items()};fail=Counter()
            for i,d in enumerate(ref):
                if i in recovered:continue
                if i not in rp:kind='reference_FP_not_required_by_GT'
                elif rp[i] in inv:kind='candidate_correct_same_GT_but_reference_mismatch'
                else:kind='reference_TP_but_candidate_FN'
                fail[kind]+=1
                if len(s['examples'])<18 and sum(x['kind']==kind for x in s['examples'])<6:
                    j=rp.get(i);ci=inv.get(j)
                    s['examples'].append({'frame':f,'kind':kind,'reference':d,'gt':targets[j] if j is not None else None,'candidate_correct':pred[ci] if ci is not None else None,'reference_candidate_iou':float(cm[i,ci]) if ci is not None else None})
            s['reference_failures'].update(fail)
            per_frame.append({'frame':f,'scheme':name,'TP':len(pairs),'FP':len(pt),'FN':len(gt_types),'fp_types':dict(Counter(pt.values())),'fn_types':dict(Counter(gt_types.values())),
                              'wrong_class_pairs':[{'predicted':pred[i]['cls'],'true':targets[j]['cls']} for i,j in wrong],'reference_failures':dict(fail),
                              'false_positives':[{'kind':kind,'prediction':pred[i]} for i,kind in pt.items()],
                              'false_negatives':[{'kind':kind,'gt':targets[j]} for j,kind in gt_types.items()]})
        if (order+1)%10==0:print(f'audited {order+1}/100',flush=True)
    prior=read(ROOT/'summary.json')
    for r in prior['rows']:
        s=summary[r['scheme']];assert sum(s['reference_failures'].values())==r['metrics']['unmatched_reference']
        assert s['totals']['FP']==r['human_fp'] and s['totals']['FN']==r['human_fn']
    save(OUT/'summary.json',summary);save(OUT/'per_frame_errors.json',per_frame)
    lines=['# 人工标注误检漏检审计：100帧完整后处理conf0.3','',
           '沿用已完成的15组推理输出，未重新推理。类别一致、精确旋转IoU≥0.5、按置信度一对一匹配；与原P/R计数逐帧核对。所有指标为逐帧实例数，不代表独立车辆数。',
           '', '|方案|TP|FP|FN|参考未恢复|其中参考自身FP|候选已正确检出同一GT但不满足参考匹配|参考正确而候选漏检|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in summary.items():
        t=s['totals'];f=s['reference_failures'];lines.append(f"|{name}|{t['TP']}|{t['FP']}|{t['FN']}|{sum(f.values())}|{f['reference_FP_not_required_by_GT']}|{f['candidate_correct_same_GT_but_reference_mismatch']}|{f['reference_TP_but_candidate_FN']}|")
    lines+=['','参考一致性失败分三类，互斥且合计等于原算法未恢复数。候选正确判定仅基于GT IoU≥0.5，不能推出其高IoU定位精度或mAP不下降。',
            '错误细分为几何诊断，不是根因证明。误分类采用剩余FP/FN之间不限类别IoU≥0.5的一对一配对，一个误分类事件同时产生一个FP和一个FN，不应重复计作两辆车。',
            '低IoU(0.1～0.5)只说明重叠不足，不能直接断言碎片；无/弱重叠不能排除标注遗漏。已保存逐帧误检/漏检框供人工复核。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('DONE',flush=True)


if __name__=='__main__':main()
