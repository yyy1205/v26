import json
from pathlib import Path
from collections import defaultdict
import pandas as pd
from run_fragment_ablation_30s import load_gt,ious,save
from mixed_slice.roi import ROI

root=Path('outputs/segment3_60_90_image_edge');source=Path('outputs/segment3_60_90_ablation')
p=json.loads((root/'protocol.json').read_text())
gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],5120,2700),p['gt'])
records={r['frame']:r for r in map(json.loads,(source/'C_ios_area.jsonl').open())}
groups={'C':source/'corrected_gt_v4/C_ios_area_mot_events.csv',**{k:root/f'{k}_mot_events.csv' for k in ('E_short_recovery','F_full_recovery')}}
evaluations={};logs={};tables={}
for k,path in groups.items():
    df=pd.read_csv(path);df=df[df.Type.isin(['MATCH','SWITCH','MISS'])];tables[k]=df
    evaluations[k]={(int(r.FrameId),int(r.OId)):dict(type=r.Type,id=None if pd.isna(r.HId) else int(r.HId)) for r in df.itertuples()}
    logs[k]=defaultdict(list)
    if k!='C':
        for e in json.loads((root/f'{k}_recovery_events.json').read_text()):logs[k][(e['frame'],e.get('det_index'))].append(e)
output={}
for gid in (250,527,448,234,275,524,285,272):
    rows=[]
    for f,r in records.items():
        boxes=[g['xywhr'] for g in gt[f] if g['id']==gid]
        if not boxes:continue
        ds=r['detections'];sim=ious(boxes,[d['xywhr'] for d in ds])[0]
        j=int(sim.argmax()) if len(sim) else None
        d=ds[j] if j is not None and sim[j]>=.5 else None
        row=dict(frame=f,gt_box=boxes[0],det=None if d is None else dict(index=j,xywhr=d['xywhr'],conf=d['conf'],edge=min(d['xywhr'][0],d['xywhr'][1],5119-d['xywhr'][0],2699-d['xywhr'][1])),groups={k:dict(eval=evaluations[k].get((f,gid)),events=logs[k].get((f,j),[]) if d else []) for k in groups})
        rows.append(row)
    summary={}
    for k in groups:
        sub=tables[k][tables[k].OId==gid];matches=sub[sub.Type!='MISS']
        deferred=[r['frame'] for r in rows if any(e['type']=='internal_deferred' for e in r['groups'][k]['events'])]
        candidates=[e for r in rows for e in r['groups'][k]['events'] if e['type']=='candidate']
        summary[k]=dict(counts=sub.Type.value_counts().to_dict(),first_matches=matches[['FrameId','HId']].head(3).to_dict('records'),last_matches=matches[['FrameId','HId']].tail(3).to_dict('records'),deferred_count=len(deferred),first_deferred=deferred[:3],candidates=candidates[:3],candidate_count=len(candidates))
    mismatch=[r for r in rows if r['groups']['C']['eval'] and r['groups']['C']['eval']['type']!='MISS' and r['groups']['F_full_recovery']['eval']['type']=='MISS']
    selected=rows[:5]
    if mismatch:
        f=mismatch[0]['frame'];selected+=[r for r in rows if f-3<=r['frame']<=f+3 and r not in selected]
    output[gid]=dict(summary=summary,rows=rows)
    print(json.dumps(dict(gt=gid,summary=summary,selected=selected)))
save(root/'other_gt_birth_audit.json',output)
