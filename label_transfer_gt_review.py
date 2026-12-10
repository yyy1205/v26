"""Separate annotated GT and prediction panels for human identity adjudication."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI

root=Path('outputs/segment3_60_90_entry_memory')
out=root/'event_review_labeled';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());summary=json.loads((root/'summary.json').read_text())
gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],5120,2700),p['gt'])
name='E_short_recovery'
records={r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())}
events=pd.read_csv(root/f'{name}_mot_events.csv')
matches=events[events.Type.isin(['MATCH','SWITCH'])]
cap=cv2.VideoCapture(p['video'])

def label(img,text,x,y,color):
    x=max(4,min(int(x),img.shape[1]-230));y=max(28,min(int(y),img.shape[0]-8))
    (w,h),_=cv2.getTextSize(text,0,.8,2)
    cv2.rectangle(img,(x-3,y-h-5),(x+w+3,y+5),(0,0,0),-1)
    cv2.putText(img,text,(x,y),0,.8,color,2,cv2.LINE_AA)

for num,e in enumerate([e for e in summary['recovery_audit'][name] if e['gt_consistent'] is False],1):
    hist=matches[matches.HId==e['id']]
    frames=[int(hist[hist.FrameId<e['frame']].iloc[-1].FrameId),e['frame'],int(hist[hist.FrameId>=e['frame']].iloc[0].FrameId)]
    top=[];bottom=[]
    for stage,f in zip(['BEFORE OCCLUSION','RECOVERY','FIRST GT MATCH'],frames):
        t=next(t for t in records[f]['tracks'] if int(t[5])==e['id'])
        ox=max(0,int(t[0])-180);oy=max(0,int(t[1])-120)
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        crop=cv2.resize(img[oy:oy+240,ox:ox+360],(720,480))
        gvis=crop.copy();pvis=crop.copy();present=[]
        for g in gt[f]:
            if g['id'] not in (e['previous_gt'],e['next_gt']):continue
            points=np.int32((poly(g['xywhr'])-[ox,oy])*2)
            if points[:,0].max()<0 or points[:,0].min()>=720 or points[:,1].max()<0 or points[:,1].min()>=480:continue
            cv2.polylines(gvis,[points],True,(0,255,0),3)
            label(gvis,f"GT ID {g['id']}",points[:,0].min(),points[:,1].min()-12,(0,255,0));present.append(g['id'])
        if not present:label(gvis,'NO TARGET GT BOX',20,40,(0,255,255))
        points=np.int32((poly(t[:5])-[ox,oy])*2)
        cv2.polylines(pvis,[points],True,(0,0,255),3)
        label(pvis,f"PRED ID {e['id']}",points[:,0].min(),points[:,1].min()-12,(0,0,255))
        for vis,row,kind in [(gvis,top,'GT ONLY'),(pvis,bottom,'PREDICTION ONLY')]:
            canvas=np.zeros((550,720,3),np.uint8);canvas[70:]=vis
            cv2.putText(canvas,f'{num}. {stage} | {kind}',(12,25),0,.65,(255,255,255),1)
            cv2.putText(canvas,f'Frame {f} | {f/p["fps"]:.3f}s',(12,55),0,.65,(255,255,255),1)
            row.append(canvas)
    path=out/f'{num}_GT{e["previous_gt"]}_GT{e["next_gt"]}.jpg'
    cv2.imwrite(str(path),np.vstack([np.hstack(top),np.hstack(bottom)]))
    print(path,flush=True)
cap.release()
