"""Exploratory two-view 640 reference: frozen gates, no GT in construction/selection."""
import time
from pathlib import Path
from collections import Counter
import numpy as np
from evaluate_slicing_gt import torch, load_gt
from audit_slicing_detection_errors import matrix, human_pairs
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save, window, assignment
from scene_slice.policy import metrics, choose, covered_scope
from compare_candidates_full_reference import report

ROOT=Path('outputs/full_pipeline_ratio_grid_conf03_100')
OUT=Path('outputs/shifted_reference_trial_100')


def main():
    q=read(ROOT/'protocol.json');cfg=q['config'];constraints=q['constraints'];OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');e.warmup()
    def axis(length):return sorted({0,length-640,*range(240,length-640+1,480)})
    windows=[window(x,y,640,e.width,e.height) for y in axis(e.height) for x in axis(e.width)]
    windows=[w for w in windows if e.roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    assert covered_scope(windows,e.width,e.height,e.roi)
    original_ids={w['id'] for w in q['schemes']['L640_R25']};novel_ids={w['id'] for w in windows}-original_ids
    protocol={'source':str(ROOT),'frames':q['frames'],'config':cfg,'windows':windows,'offset_px':240,'stride_px':480,'support_iou_strict':.8,
              'require_novel_shifted_source':True,'candidate_constraints':constraints,
              'notes':['Reference and shifted detections use identical complete fusion and input conf0.3.','Reliable reference retains original geometry only when same-class shifted detection matches IoU>0.8 and has at least one novel source window.',
                       'Unconfirmed detections from either view remain uncertain, not labelled false. This first trial does not add them into reliable reference.',
                       'Human GT audit is computed separately, never used in reference construction or selection. Previously used 100 development frames; not independent validation.',
                       'Candidate latencies and predictions reused from completed full-pipeline experiment. New shifted inference is additional offline overhead.']}
    if (OUT/'protocol.json').exists() and read(OUT/'protocol.json')!=protocol:raise ValueError('Protocol mismatch')
    save(OUT/'protocol.json',protocol)
    gt=load_gt(set(q['frames']),e.roi);comparisons={name:[] for name in q['schemes']};audit={name:Counter() for name in ['original','shifted','reliable','uncertain_original','uncertain_shifted']};records=[];costs=[]
    for order,f in enumerate(q['frames']):
        path=OUT/'frames'/f'{f:06d}_shifted.json'
        if path.exists():entry=read(path)
        else:
            image=e.frame(f);sync();start=time.perf_counter();raw=e.raw(f,image,windows,cached=False);shifted=sorted(e.fuse(raw),key=lambda d:-d['conf']);sync()
            entry={'frame':f,'predictions':shifted,'detection_seconds':time.perf_counter()-start};save(path,entry)
        shifted=entry['predictions'];costs.append(entry['detection_seconds']);original=read(ROOT/'frames'/f'{f:06d}_L640_R25.json')['predictions']
        start=time.perf_counter();mat=matrix(original,shifted);valid=mat>.8
        if original and shifted:
            valid&=np.array([d['cls'] for d in original])[:,None]==np.array([d['cls'] for d in shifted])[None]
            valid&=np.array([bool(set(d.get('sources',[]))&novel_ids) for d in shifted])[None]
        pairs=assignment(mat,valid);oi={i for i,j in pairs};sj={j for i,j in pairs}
        reliable=[d for i,d in enumerate(original) if i in oi];uo=[d for i,d in enumerate(original) if i not in oi];us=[d for j,d in enumerate(shifted) if j not in sj]
        build_seconds=time.perf_counter()-start
        for name in comparisons:
            pred=read(ROOT/'frames'/f'{f:06d}_{name}.json')['predictions'];r=report(reliable,pred,constraints);r['frame']=f;comparisons[name].append(r)
        frame_audit={}
        for name,ds in [('original',original),('shifted',shifted),('reliable',reliable),('uncertain_original',uo),('uncertain_shifted',us)]:
            hm=matrix(ds,gt[f]);hp=human_pairs(ds,gt[f],hm);counts={'predictions':len(ds),'TP':len(hp),'FP':len(ds)-len(hp),'GT':len(gt[f]),'FN':len(gt[f])-len(hp)}
            audit[name].update(counts);frame_audit[name]=counts
        records.append({'frame':f,'original':len(original),'shifted':len(shifted),'reliable':len(reliable),'uncertain_original':len(uo),'uncertain_shifted':len(us),'build_seconds':build_seconds,'human_audit':frame_audit})
        save(OUT/'references'/f'{f:06d}.json',{'reliable':reliable,'uncertain_original':uo,'uncertain_shifted':us,'matched_pairs':pairs})
        save(OUT/'progress.json',{'done':order+1,'total':len(q['frames'])});print(f'completed {order+1}/100',flush=True)
    prior=read(ROOT/'summary.json');rows=[]
    for src in prior['rows']:
        row={k:v for k,v in src.items() if k!='metrics'};row['metrics']=metrics(comparisons[src['scheme']],constraints);rows.append(row)
    selected,reason=choose(rows);best=next(r for r in rows if r['id']==selected);ref=next(r for r in rows if r['id']=='reference')
    human={}
    for name,c in audit.items():human[name]={**dict(c),'P':c['TP']/max(1,c['predictions']),'R':c['TP']/max(1,c['GT'])}
    result={'selected':best['scheme'],'old_selected':prior['selected'],'reason':reason,'rows':rows,'human_audit':human,'shifted_window_count':len(windows),
            'shared_window_count':len(windows)-len(novel_ids),'extra_detection_seconds':sum(costs),'reference_build_seconds':sum(r['build_seconds'] for r in records),
            'speedup_reusing_prior_timing':ref['mean_seconds']/best['mean_seconds']}
    save(OUT/'summary.json',result);save(OUT/'per_frame.json',records);save(OUT/'reference_comparisons.json',comparisons)
    lines=['# 错位640复核参考试验','',f'100帧，同ROI、模型、完整后处理、输入conf0.3、batch8。新增{len(windows)}个错位窗口，水平/垂直移动半步长240像素，边缘补齐；检查ROI全覆盖。',
           '同类一对一IoU>0.8且错位结果有新窗口支持才保留为可靠参考。其余目标标记不确定，不等同误检。人工标注只审计，不参与构建/选择。',
           f"原选择：{prior['selected']}；新选择：{best['scheme']}；原因：{reason}。",'',
           '|参考类型|目标数|TP|FP|FN|P %|GT覆盖率 %|','|---|---:|---:|---:|---:|---:|---:|']
    for name in ['original','shifted','reliable']:
        a=human[name];lines.append(f"|{name}|{a['predictions']}|{a['TP']}|{a['FP']}|{a['FN']}|{a['P']*100:.3f}|{a['R']*100:.3f}|")
    lines+=['','|候选|新参考恢复率 %|达标|原完整检测ms/原图|','|---|---:|---|---:|']
    for r in rows:lines.append(f"|{r['scheme']}|{r['metrics']['reference_recovery']*100:.3f}|{r['metrics']['passes']}|{r['mean_seconds']*1000:.2f}|")
    lines+=['',f"新增错位推理合计{sum(costs):.2f}秒（不含视频解码）；参考匹配构建{result['reference_build_seconds']:.2f}秒。此开销不是后续每帧的部署开销。",
            '本次是两次640视图交集参考的探索性试验。保留原640几何，可能仍有尺度偏向；共同误检仍会进入参考，不确定目标可能是真实困难目标。不能因参考精确率提高而忽略覆盖率损失，也不能据此声称mAP损失≤0.5个百分点或独立验证通过。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',flush=True)


if __name__=='__main__':main()
