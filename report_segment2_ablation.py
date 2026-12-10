"""Post-hoc GT audit and review artifacts for the frozen second segment."""
import json,hashlib,argparse
from pathlib import Path
import pandas as pd
import numpy as np,cv2
from run_fragment_ablation_30s import load_gt,poly,ious,save
from mixed_slice.roi import ROI

parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('outputs/segment2_30_60_ablation'))
root=parser.parse_args().out
p=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
s=json.loads((root/'summary.json').read_text(encoding='utf-8'))
cfg=p['detector'];roi=ROI(cfg['roi'],5120,2700)
gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
v3=Path('outputs/identity_recovery_slim1600r20_8d/corrected_gt_v3/mota_corrected_v3.xml')
gt3=load_gt(p['stop_frame_exclusive'],roi,v3)
assert all(gt[f]==gt3[f] for f in range(p['start_frame'],p['stop_frame_exclusive']))
save(root/'gt_version_check.json',dict(v3=str(v3),sha256=hashlib.sha256(v3.read_bytes()).hexdigest(),
    identical_gt_in_evaluated_range=True,note='V3 only changes frames797-813; GT records in evaluated range are exactly unchanged.'))
names=list(p['variants']);audits={};records={};events={}
review=root/'event_review';review.mkdir(exist_ok=True)
for name in names:
    records[name]={r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())}
    assert len(records[name])==s['frames']
    events[name]=pd.read_csv(root/f'{name}_mot_events.csv')
    if not name.startswith(('E_','F_')):continue
    ev=json.loads((root/f'{name}_recovery_events.json').read_text())
    matches=events[name][events[name].Type.isin(['MATCH','SWITCH'])]
    audit=[];deferred=[]
    for e in ev:
        f=e['frame']
        if e['type']=='internal_deferred':
            # idx indexes this frame's postprocessed detections, not global raw windows.
            ds=records[name][f]['detections'];idx=e['det_index']
            if 0<=idx<len(ds):
                sim=ious([x['xywhr'] for x in gt[f]],[ds[idx]['xywhr']])
                gid=gt[f][int(sim[:,0].argmax())]['id'] if len(sim) and sim.max()>=.5 else None
            else:gid=None
            deferred.append(dict(frame=f,gt=gid))
        if e['type']!='recovered':continue
        hist=matches[matches.HId==e['id']]
        prior=hist[hist.FrameId<f];future=hist[hist.FrameId>=f]
        before=None if prior.empty else int(prior.iloc[-1].OId)
        after=None if future.empty else int(future.iloc[0].OId)
        audit.append(dict(e,previous_gt=before,next_gt=after,
            previous_match_frame=None if prior.empty else int(prior.iloc[-1].FrameId),
            next_match_frame=None if future.empty else int(future.iloc[0].FrameId),
            gt_consistent=None if before is None or after is None else before==after))
    audits[name]=audit
    save(root/f'{name}_gt_audit.json',dict(recoveries=audit,internal_deferred_occurrences=len(deferred),
        deferred_with_gt=sum(e['gt'] is not None for e in deferred),
        deferred_unique_gt=sorted({e['gt'] for e in deferred if e['gt'] is not None}),
        deferred_occurrences=deferred))

for f in range(p['start_frame'],p['stop_frame_exclusive']):
    assert records['C_ios_area'][f]['detections']==records['E_short_recovery'][f]['detections']==records['F_full_recovery'][f]['detections']
save(root/'comparison_checks.json',dict(all_groups_complete=True,identical_C_E_F_detections=True,
    frame_range=[p['start_frame'],p['stop_frame_exclusive']],gt_v2_v3_identical_in_segment=True))

# Localize all changed per-GT misses, including persistent birth-gate failures.
miss_changes={}
for name in audits:
    base=events['C_ios_area'];current=events[name]
    bm=base[base.Type=='MISS'].groupby('OId').size().to_dict()
    cm=current[current.Type=='MISS'].groupby('OId').size().to_dict()
    miss_changes[name]=sorted([dict(gt=int(g),baseline_misses=int(bm.get(g,0)),
        recovery_misses=int(cm.get(g,0)),delta=int(cm.get(g,0)-bm.get(g,0)))
        for g in set(bm)|set(cm) if bm.get(g,0)!=cm.get(g,0)],key=lambda x:-x['delta'])
save(root/'per_gt_miss_changes.json',miss_changes)
identity_events={name:[dict(frame=int(e.FrameId),type=e.Type,gt=int(e.OId),id=int(e.HId))
    for e in ev[ev.Type.isin(['SWITCH','TRANSFER'])].itertuples()] for name,ev in events.items()}
save(root/'identity_events.json',identity_events)

# Every recovery gets a before/at/after review sheet, independent of its GT verdict.
cap=cv2.VideoCapture(p['video'])
for name,audit in audits.items():
    for i,e in enumerate(audit):
        frames=[e['previous_match_frame'],e['frame'],e['next_match_frame']]
        frames=[max(p['start_frame'],min(p['stop_frame_exclusive']-1,f if f is not None else e['frame'])) for f in frames]
        centers=[]
        for f in frames:
            centers += [t[:2] for t in records[name][f]['tracks'] if int(t[5])==e['id']]
            centers += [g['xywhr'][:2] for g in gt[f] if g['id'] in (e['previous_gt'],e['next_gt'])]
        if not centers:continue
        c=np.array(centers);lo=np.maximum(0,np.floor(c.min(0)-140)).astype(int)
        hi=np.minimum([5120,2700],np.ceil(c.max(0)+140)).astype(int)
        panels=[]
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
            crop=img[lo[1]:hi[1],lo[0]:hi[0]].copy()
            for g in gt[f]:
                if g['id'] in (e['previous_gt'],e['next_gt']):
                    pts=np.int32(poly(g['xywhr'])-lo);cv2.polylines(crop,[pts],True,(0,255,0),2)
                    cv2.putText(crop,f'GT{g["id"]}',tuple(pts[0]),0,.5,(0,255,0),1)
            for t in records[name][f]['tracks']:
                if int(t[5])==e['id']:
                    pts=np.int32(poly(t[:5])-lo);cv2.polylines(crop,[pts],True,(0,0,255),2)
            # Letterbox avoids distorted vehicle geometry.
            scale=min(640/crop.shape[1],400/crop.shape[0]);im=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
            panel=np.zeros((460,640,3),np.uint8);panel[60:60+im.shape[0],:im.shape[1]]=im
            cv2.putText(panel,f'{name} frame {f} / {f/p["fps"]:.2f}s',(8,22),0,.48,(255,255,255),1)
            cv2.putText(panel,f'Pred {e["id"]} RED; GT GREEN; dormant={e["from_dormant"]}',(8,45),0,.43,(255,255,255),1)
            panels.append(panel)
        e['visualization']=f'event_review/{name}_{i+1:02d}_frame{e["frame"]}.jpg'
        cv2.imwrite(str(root/e['visualization']),np.hstack(panels))
cap.release()
save(root/'all_recovery_audit.json',audits)
labels=dict(A_nms='A：NMS',B_ios_conf='B：IOS＋置信度优选',C_ios_area='C：IOS＋面积优选',D_truncation='D：C＋截断评分过滤',E_short_recovery='E：C＋短期恢复',F_full_recovery='F：C＋短期恢复＋长期池')
lines=[f"# 0037视频{p['time_range']}秒：六组消融实验",'',
    f"独立初始化；第{p['start_frame']}～{p['stop_frame_exclusive']-1}帧，共{s['frames']}帧。轻量化MobileNetV4＋SlimNeck＋20%剪枝微调模型；1600切片、20%重叠、输入640、8维跟踪。",
    f"同一份原始检测缓存；正常IoU关联不加入ReID。启动宽限{p['policies']['F_full_recovery']['startup_frames']}帧，其余恢复阈值固定，未依据本段结果调整。E/F均有ROI入口约束，只有F保留超时身份。",
    'GT采用身份修正版；后续第一段框修正版v3在本段所有标注与评分版逐条完全一致，见gt_version_check.json。','',
    '|组别|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|跟踪 ms/帧|后处理 ms/帧|',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,m in s['results'].items():
    lines.append(f"|{labels[name]}|{m['mota']*100:.4f}|{m['idf1']*100:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|{m['track_ms']:.2f}|{m['post_ms']:.2f}|")
lines+=['','## 检测后处理结果','', '|组别|Precision %|Recall %|TP|FP|FN|','|---|---:|---:|---:|---:|---:|']
for name in names[:4]:
    d=s['results'][name]['detection']
    lines.append(f"|{labels[name]}|{100*d['tp']/max(1,d['tp']+d['fp']):.4f}|{100*d['tp']/max(1,d['tp']+d['fn']):.4f}|{d['tp']}|{d['fp']}|{d['fn']}|")
lines+=['','检测指标为固定置信度阈值下、类别一致且旋转框IoU≥0.5的匹配结果，不是mAP。E/F检测结果与C一致。']
lines+=['','## 恢复逐事件核查','',
    '|组别|恢复帧|秒|旧ID|此前GT|之后GT|GT一致|来自长期池|相似度|可视化|',
    '|---|---:|---:|---:|---:|---:|---|---|---:|---|']
for name,audit in audits.items():
    for e in audit:
        lines.append(f"|{name}|{e['frame']}|{e['frame']/p['fps']:.3f}|{e['id']}|{e['previous_gt']}|{e['next_gt']}|{e['gt_consistent']}|{e['from_dormant']}|{e['similarity']:.4f}|[查看]({e.get('visualization','')})|")
lines+=['','## 事件计数与范围','']
for name in audits:
    m=s['results'][name];a=json.loads((root/f'{name}_gt_audit.json').read_text())
    lines.append(f"- {name}：{m['event_counts']}；结束时长期池{m['dormant']}个身份；内部拒绝新建ID共{a['internal_deferred_occurrences']}个检测帧事件，其中{a['deferred_with_gt']}次能匹配GT，涉及{len(a['deferred_unique_gt'])}个不同GT。")
lines+=['','## 相对C组的逐车漏跟变化','', '|组别|GT|C组FN|恢复组FN|变化|','|---|---:|---:|---:|---:|']
for name,changes in miss_changes.items():
    for change in changes:
        lines.append(f"|{name}|{change['gt']}|{change['baseline_misses']}|{change['recovery_misses']}|{change['delta']:+d}|")
lines+=['','所有组的IDSW与TRANSFER逐事件记录见identity_events.json。']
lines+=['','## 相邻分组差值','', '|比较|MOTA变化（百分点）|IDF1变化（百分点）|IDSW变化|FP变化|FN变化|', '|---|---:|---:|---:|---:|---:|']
for before,after in [('A_nms','B_ios_conf'),('B_ios_conf','C_ios_area'),('C_ios_area','D_truncation'),('C_ios_area','E_short_recovery'),('E_short_recovery','F_full_recovery')]:
    a,b=s['results'][before],s['results'][after]
    lines.append(f"|{before} → {after}|{100*(b['mota']-a['mota']):+.4f}|{100*(b['idf1']-a['idf1']):+.4f}|{int(b['num_switches']-a['num_switches']):+d}|{int(b['num_false_positives']-a['num_false_positives']):+d}|{int(b['num_misses']-a['num_misses']):+d}|")
lines+=['','- 恢复正确性由恢复前后GT匹配辅助判定；缺少前/后匹配的事件记为未判定，不能当作成功。若跨GT，需结合可视化确认是否标注问题；本段GT未按实验结果继续修改。',
    '- 本实验仍是同一场景的相邻时间段，不能替代跨视频验证。长期池是否有效以实际from_dormant恢复及其身份正确性判断。',
    f"- 所有ROI边界暂以60像素带近似出入口，启动宽限{p['policies']['F_full_recovery']['startup_frames']}帧；内部未恢复检测不创建ID，其漏检计入指标。",
    '- 跟踪耗时包含正常匹配、裁剪存储及触发的ReID；不含检测、视频解码、GT评分。各组逐帧轮换执行顺序，单次测量。',
    '- C/E/F使用完全相同的后处理结果；其后处理耗时为同次共用处理的耗时。检测耗时逐帧记录在summary.json的raw_timing。']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(results=s['results'],audit=audits),ensure_ascii=False,indent=2))
