"""Cached-output diagnostic: full-fusion reference versus ordinary-NMS candidates."""
from pathlib import Path
import numpy as np
from mixed_slice.core import read, save, rotated_iou, assignment, points
from scene_slice.policy import metrics, choose


def report(ref,pred,cfg):
    a=np.asarray([d.get('points',points(d['xywhr'])) for d in ref],np.float32)
    b=np.asarray([d.get('points',points(d['xywhr'])) for d in pred],np.float32)
    mat=np.zeros((len(ref),len(pred)))
    if len(a) and len(b):
        broad=(np.all(a.max(1)[:,None]>=b.min(1)[None],axis=2)&np.all(b.max(1)[None]>=a.min(1)[:,None],axis=2))
        broad&=np.array([d['cls'] for d in ref])[:,None]==np.array([d['cls'] for d in pred])[None]
        for i,j in zip(*np.where(broad)):
            mat[i,j]=rotated_iou({'points':a[i]},{'points':b[j]})
    threshold=np.nextafter(cfg['match_iou'],np.inf) if cfg['match_iou_strict'] else cfg['match_iou']
    pairs=assignment(mat,mat>=threshold);used={j for i,j in pairs}
    return {'reference_count':len(ref),'matched':len(pairs),'matches':[{'iou':float(mat[i,j])} for i,j in pairs],
            'additional_detections':[d for j,d in enumerate(pred) if j not in used]}


def main():
    root=Path('outputs/slicing_ratio_grid_100_roi');refroot=Path('outputs/slicing_640_r25_full_postprocess_100');out=Path('outputs/candidates_vs_full_reference_100')
    protocol=read(root/'protocol.json');rp=read(refroot/'protocol.json');assert protocol['frames']==rp['frames']
    cfg=read('scene_slices_config.json')['constraints'];summaries=read(root/'summary.json');full=next(r for r in read(refroot/'summary.json') if r['scheme']=='full_pipeline')
    reports={mode:{r['scheme']:[] for r in summaries} for mode in ['all_cached','output_conf03']}
    for k,index in enumerate(protocol['frames']):
        reference=read(refroot/'frames'/f'{index:06d}_full_pipeline.json')['predictions']
        for row in summaries:
            name=row['scheme'];pred=read(root/'frames'/f'{index:06d}_{name}.json')['predictions']
            for mode in reports:
                rr=reference if mode=='all_cached' else [d for d in reference if d['conf']>=.3]
                pp=pred if mode=='all_cached' else [d for d in pred if d['conf']>=.3]
                r=report(rr,pp,cfg);r['frame']=index;reports[mode][name].append(r)
        if (k+1)%10==0:print(f'compared {k+1}/100',flush=True)
    result={};lines=['# 完整后处理参考与15个普通NMS候选：缓存诊断','',
    '参考为640+25%完整后处理，候选为原15组普通NMS输出。100帧一致；无GPU重测。此比较存在后处理不一致，只能诊断选择变化。',
    '沿用原算法：同类别一对一精确旋转IoU>0.8，参考恢复率≥99%，已匹配IoU中位数及P10≥0.8；达标后按原实测耗时选最快，无更快达标候选则回退完整参考。',
    '全部缓存来自conf=0.001输入；output_conf03仅过滤最终输出，不能还原以conf=0.3输入完整后处理的效果。不同运行时段的耗时仅供此次缓存选择使用。']
    for mode,per_name in reports.items():
        rows=[]
        for src in summaries:
            name=src['scheme'];m=metrics(per_name[name],cfg)
            rows.append({'id':name,'metrics':m,'mean_seconds':src['ms_per_original_frame']/1000,'mAP50_95_human':src['mAP50_95']})
        refrow={'id':'reference','metrics':{'passes':True},'mean_seconds':full['ms_per_original_frame']/1000}
        selected,reason=choose([refrow]+rows)
        result[mode]={'selected':selected,'reason':reason,'rows':rows}
        lines+=['',f'## {mode}',f'选择：{selected}；原因：{reason}。','', '|候选|参考恢复率 %|IoU中位数|IoU P10|达标|原检测ms/原图|','|---|---:|---:|---:|---|---:|']
        for row in rows:
            m=row['metrics'];lines.append(f"|{row['id']}|{100*m['reference_recovery']:.3f}|{m['matched_iou_median']:.4f}|{m['matched_iou_p10']:.4f}|{m['passes']}|{row['mean_seconds']*1000:.2f}|")
    save(out/'summary.json',{'constraints':cfg,'reference':str(refroot),'candidates':str(root),'results':result})
    save(out/'per_frame.json',reports)
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('DONE',flush=True)


if __name__=='__main__':main()
