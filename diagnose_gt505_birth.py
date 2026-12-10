import json
from pathlib import Path
import pandas as pd
from run_fragment_ablation_30s import load_gt, ious, save
from mixed_slice.roi import ROI

root=Path('outputs/segment3_60_90_image_edge')
source=Path('outputs/segment3_60_90_ablation')
p=json.loads((root/'protocol.json').read_text())
gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],5120,2700),p['gt'])
records={r['frame']:r for r in map(json.loads,(source/'C_ios_area.jsonl').open())}
groups={'C':source/'corrected_gt_v4/C_ios_area_mot_events.csv',**{k:root/f'{k}_mot_events.csv' for k in ('E_short_recovery','F_full_recovery')}}
ev={k:pd.read_csv(v) for k,v in groups.items()}
logs={k:json.loads((root/f'{k}_recovery_events.json').read_text()) for k in groups if k!='C'}
out=[]
for f in range(1799,2698):
    boxes=[g['xywhr'] for g in gt[f] if g['id']==505]
    if not boxes:continue
    ds=records[f]['detections'];sim=ious(boxes,[d['xywhr'] for d in ds])[0]
    idx=int(sim.argmax()) if len(sim) else None
    d=ds[idx] if idx is not None and sim[idx]>=.5 else None
    row=dict(frame=f,detection=None if d is None else dict(index=idx,box=d['xywhr'],conf=d['conf'],iou=float(sim[idx])),groups={})
    for k,df in ev.items():
        sub=df[(df.FrameId==f)&(df.OId==505)&df.Type.isin(['MATCH','SWITCH','MISS'])]
        row['groups'][k]=dict(evaluation=sub[['Type','HId']].fillna(-1).to_dict('records'),events=[e for e in logs.get(k,[]) if e['frame']==f and d is not None and e.get('det_index')==idx])
    out.append(row)
save(root/'gt505_start/log_audit.json',out)
for row in out:
    if row['frame']<=1860 or row['frame'] in (2450,2451,2452,2636,2637,2638):print(json.dumps(row))
for k,df in ev.items():
    sub=df[(df.OId==505)&df.Type.isin(['MATCH','SWITCH','MISS'])]
    print(k,'counts',sub.Type.value_counts().to_dict(),'first_matches',sub[sub.Type!='MISS'][['FrameId','Type','HId']].head(3).to_dict('records'))
for f in range(1818,1825):
    ds=[(i,d) for i,d in enumerate(records[f]['detections']) if d['xywhr'][0]<150 and 1640<d['xywhr'][1]<1770]
    print('PRE_GT',f,ds)
