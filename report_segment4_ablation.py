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
cfg=p['detector'];width,height=p.get('video_size',[5120,2700]);roi=ROI(cfg['roi'],width,height)
gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
assert hashlib.sha256(Path(p['gt']).read_bytes()).hexdigest()==p['gt_sha256']
save(root/'gt_version_check.json',dict(gt=p['gt'],sha256=p['gt_sha256'],verified=True))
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
    frame_range=[p['start_frame'],p['stop_frame_exclusive']],gt_hash_verified=True))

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
        c=np.array(centers);lo=np.maximum(0,np.floor(c.min(0)-450)).astype(int)
        hi=np.minimum([width,height],np.ceil(c.max(0)+450)).astype(int)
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
lines=[f"# Tracking ablation {p['time_range']} seconds",'',
    f"Lightweight model; slice{p['slice_size']} overlap{100*p['overlap']:g}%; 8D; GT: {p['gt']}; policies recorded in protocol.json.",
    'A=NMS, B=IOS/confidence, C=IOS/area, E=C+short recovery, F=E+dormant pool.'+(' D=C+truncation.' if 'D_truncation' in names else ''),'',
    '|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
for name,m in s['results'].items():
    lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
lines+=['','## Recovery audit','']
for name,audit in audits.items():
    for e in audit:lines.append(f"- {name}, frame {e['frame']}: GT{e['previous_gt']} -> GT{e['next_gt']}, consistent={e['gt_consistent']}, dormant={e['from_dormant']}; [view]({e.get('visualization','')})")
lines+=['','## Per-GT FN changes relative to C','']
for name,changes in miss_changes.items():
    for c in changes:lines.append(f"- {name}, GT{c['gt']}: {c['baseline_misses']} -> {c['recovery_misses']} ({c['delta']:+d})")
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(results=s['results'],audit=audits),indent=2))
