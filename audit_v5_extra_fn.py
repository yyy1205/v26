import json
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
import cv2,numpy as np
from run_fragment_ablation_30s import load_gt,ious,poly,save
from mixed_slice.roi import ROI
root=Path('outputs/segment3_60_90_entry_memory');v5=root/'corrected_gt_v5';out=v5/'fn_audit';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
gt=load_gt(p['stop_frame_exclusive'],roi,v5/'mota_corrected_v5.xml')
base=pd.read_csv(v5/'original_ablation/C_ios_area_mot_events.csv');new=pd.read_csv(v5/'entry_memory/F_full_recovery_mot_events.csv')
def miss(df):return {(int(r.FrameId),int(r.OId)) for r in df[df.Type=='MISS'].itertuples()}
bm,nm=miss(base),miss(new);extra=nm-bm;saved=bm-nm
changes=Counter(g for f,g in extra);gains=Counter(g for f,g in saved)
records={r['frame']:r for r in map(json.loads,Path('outputs/segment3_60_90_ablation/C_ios_area.jsonl').open())}
logs=defaultdict(list)
for e in json.loads((root/'F_full_recovery_recovery_events.json').read_text()):logs[(e['frame'],e.get('det_index'))].append(e)
def ranges(frames):
    result=[]
    for f in sorted(frames):
        if result and f==result[-1][1]+1:result[-1][1]=f
        else:result.append([f,f])
    return result
result={};cap=cv2.VideoCapture(p['video'])
for gid,count in changes.most_common():
    rows=[]
    for f,g in sorted(extra):
        if g!=gid:continue
        box=next(g['xywhr'] for g in gt[f] if g['id']==gid);ds=records[f]['detections'];sim=ious([box],[d['xywhr'] for d in ds])[0]
        i=int(sim.argmax());d=ds[i];valid=sim[i]>=.5
        rows.append(dict(frame=f,box=box,det=d if valid else None,iou=float(sim[i]),events=logs[(f,i)] if valid else []))
    first=rows[0];f0=first['frame'];b=first['box'];ox=max(0,int(b[0])-270);oy=max(0,int(b[1])-160)
    panels=[]
    for f in [max(1799,f0-60),max(1799,f0-30),f0,f0+10]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        crop=img[oy:oy+320,ox:ox+540].copy()
        contours,_=cv2.findContours(roi.mask[oy:oy+320,ox:ox+540],cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(crop,contours,-1,(0,255,255),2)
        for g in gt[f]:
            if g['id']==gid:cv2.polylines(crop,[np.int32(poly(g['xywhr'])-[ox,oy])],True,(0,255,0),2)
        for d in records[f]['detections']:
            x,y=d['xywhr'][:2]
            if ox<x<ox+540 and oy<y<oy+320:cv2.polylines(crop,[np.int32(poly(d['xywhr'])-[ox,oy])],True,(255,160,0),1)
        panel=np.zeros((350,540,3),np.uint8);panel[30:]=crop;cv2.putText(panel,f'GT{gid} frame {f}: yellow ROI / green GT / blue det',(5,20),0,.4,(255,255,255),1);panels.append(panel)
    cv2.imwrite(str(out/f'gt{gid}_roi.jpg'),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    sub=new[(new.OId==gid)&new.Type.isin(['MATCH','SWITCH'])]
    result[gid]=dict(extra=count,saved=gains[gid],base_fn=sum(g==gid for f,g in bm),new_fn=sum(g==gid for f,g in nm),ranges=ranges([r['frame'] for r in rows]),
        detection_present=sum(r['det'] is not None for r in rows),event_counts=dict(Counter(e['type'] for r in rows for e in r['events'])),first_match=None if sub.empty else int(sub.iloc[0].FrameId),rows=rows)
    print(gid,json.dumps({k:v for k,v in result[gid].items() if k!='rows'}),json.dumps(rows[:2]),flush=True)
cap.release();save(out/'audit.json',dict(extra=len(extra),saved=len(saved),net=len(extra)-len(saved),gains=dict(gains),targets=result))
print('TOTAL',len(extra),len(saved),len(extra)-len(saved))
