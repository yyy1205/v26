# -*- coding: utf-8 -*-
import os,sys,json
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import pandas as pd
import numpy as np
from run_fragment_ablation_30s import load_gt,ious
from mixed_slice.roi import ROI
OUT=ROOT/'outputs/scene2_0193_gt_corrected_v3'; EVAL=OUT/'evaluation'
BASE=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou0'
CTRL=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou010_control'
def read(p):return json.loads(p.read_text(encoding='utf8'))
transfers={}
for name in ['E_short_recovery','F_full_recovery']:
    ev=pd.read_csv(EVAL/'640_iou0'/f'{name}_mot_events.csv');matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
    audit=read(BASE/f'{name}_gt_audit.json')['recoveries'];rows=[]
    for e in ev[ev.Type=='TRANSFER'].itertuples():
        before=matches[(matches.HId==e.HId)&(matches.FrameId<e.FrameId)].iloc[-1]
        rec=[r for r in audit if r['id']==e.HId and before.FrameId<r['frame']<=e.FrameId]
        rows.append(dict(frame=int(e.FrameId),seconds=e.FrameId/25,id=int(e.HId),previous_gt=int(before.OId),next_gt=int(e.OId),previous_frame=int(before.FrameId),recovery=rec))
    transfers[name]=rows
name='F_full_recovery'
tables={label:pd.read_csv(EVAL/f'640_iou{gate}'/f'{group}_mot_events.csv') for label,gate,group in [('C',0,'C_ios_area'),('iou0',0,name),('iou01',0.1,name)]}
misses={k:d[d.Type=='MISS'].groupby('OId').size().to_dict() for k,d in tables.items()}
top=sorted(misses['iou01'],key=lambda g:-misses['iou01'][g])[:12]
p=read(CTRL/'protocol.json');w,h=p['video_size'];gt=load_gt(1125,ROI(p['detector']['roi'],w,h),OUT/'mota02_corrected_v3.xml')
records={r['frame']:r for r in map(json.loads,(CTRL/f'{name}.jsonl').open())}
events=read(CTRL/f'{name}_recovery_events.json');defer=defaultdict(set);rejected=defaultdict(list)
for e in events:
    if e['type']=='internal_deferred':defer[e['frame']].add(e['det_index'])
    if e['type']=='recovery_iou_rejected':rejected[(e['frame'],e['det_index'])].append(e)
rows=[]
for gid in top:
    frames=tables['iou01'].query('Type == "MISS" and OId == @gid').FrameId.astype(int).tolist()
    detection=0;blocked=0;reject_frames=0;confs=[]
    for f in frames:
        g=next(g for g in gt[f] if g['id']==gid);ds=records[f]['detections']
        mat=ious([g['xywhr']],[d['xywhr'] for d in ds]);valid=[i for i,d in enumerate(ds) if d['cls']==g['cls'] and mat[0,i]>=.5]
        if valid:
            i=max(valid,key=lambda i:mat[0,i]);detection+=1;confs.append(ds[i]['conf'])
            blocked+=i in defer[f];reject_frames+=bool(rejected.get((f,i)))
    hit=tables['iou01'][(tables['iou01'].OId==gid)&tables['iou01'].Type.isin(['MATCH','SWITCH'])]
    rows.append(dict(gt=int(gid),FN_iou01=int(misses['iou01'][gid]),FN_iou0=int(misses['iou0'].get(gid,0)),FN_C=int(misses['C'].get(gid,0)),delta_vs_iou0=int(misses['iou01'][gid]-misses['iou0'].get(gid,0)),miss_first=min(frames),miss_last=max(frames),miss_frames_with_detection=detection,miss_frames_internal_deferred=int(blocked),miss_frames_with_iou_rejection=int(reject_frames),first_track_frame=int(hit.FrameId.min()) if len(hit) else None,max_detection_conf=max(confs,default=None)))
payload=dict(transfers=transfers,fn_total={k:int(sum(v.values())) for k,v in misses.items()},fn_top=rows)
(OUT/'640_transfer_fn_investigation.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(payload,ensure_ascii=False,indent=2))
