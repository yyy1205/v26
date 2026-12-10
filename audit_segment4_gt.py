import json,xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import cv2,numpy as np
from run_fragment_ablation_30s import load_gt,poly,save
from mixed_slice.roi import ROI
root=Path('outputs/segment4_90_120_ablation');out=root/'gt_review';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],5120,2700),p['gt'])
cap=cv2.VideoCapture(p['video']);review=[];seen=set()
for name in ['F_full_recovery','E_short_recovery']:
    ev=pd.read_csv(root/f'{name}_mot_events.csv');matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
    for e in ev[ev.Type=='TRANSFER'].itertuples():
        prior=matches[(matches.HId==e.HId)&(matches.FrameId<e.FrameId)].iloc[-1]
        a,b=int(prior.OId),int(e.OId);fa,fb=int(prior.FrameId),int(e.FrameId)
        if (a,b) in seen:continue
        seen.add((a,b));num=len(review)+1
        overlap=[f for f,gs in gt.items() if a in {g['id'] for g in gs} and b in {g['id'] for g in gs}]
        panels=[]
        pairs=[(fa,a,'PREVIOUS GT'),(fb,b,'NEXT GT')]
        if overlap:
            f=min(overlap,key=lambda x:abs(x-fb));pairs.extend([(f,a,'SAME FRAME: OLD GT'),(f,b,'SAME FRAME: NEW GT')])
        for f,gid,title in pairs:
            g=next(g for g in gt[f] if g['id']==gid);x,y=g['xywhr'][:2]
            ox=max(0,min(4760,int(x)-180));oy=max(0,min(2460,int(y)-120))
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
            crop=cv2.resize(img[oy:oy+240,ox:ox+360],(720,480))
            pts=np.int32((poly(g['xywhr'])-[ox,oy])*2);cv2.polylines(crop,[pts],True,(0,255,0),3)
            pos=(max(5,min(490,int(pts[:,0].min()))),max(32,int(pts[:,1].min())-12))
            cv2.putText(crop,f'GT ID {gid}',pos,0,.9,(0,0,0),6,cv2.LINE_AA);cv2.putText(crop,f'GT ID {gid}',pos,0,.9,(0,255,0),2,cv2.LINE_AA)
            canvas=np.zeros((550,720,3),np.uint8);canvas[70:]=crop
            cv2.putText(canvas,f'{num}. {title}: GT{gid}',(10,26),0,.7,(255,255,255),1)
            cv2.putText(canvas,f'Frame {f} | {f/p["fps"]:.3f}s | GREEN = GT',(10,55),0,.65,(255,255,255),1);panels.append(canvas)
        path=out/f'{num:02d}_GT{a}_GT{b}.jpg';cv2.imwrite(str(path),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
        r=dict(number=num,group=name,previous_gt=a,next_gt=b,previous_frame=fa,transfer_frame=fb,seconds=fb/p['fps'],overlap_frames=len(overlap),overlap_example=overlap[:3],image=str(path));review.append(r);print(json.dumps(r),flush=True)
cap.release();save(out/'audit.json',review)
