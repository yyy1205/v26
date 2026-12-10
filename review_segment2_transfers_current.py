"""Wide-context, directly labeled review of all current segment2 TRANSFER events."""
import json,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np,pandas as pd
from mixed_slice.roi import ROI
from run_fragment_ablation_30s import load_gt,poly,save

root=Path('outputs/four_segments_newroi_entry80_gt7/segment2_30_60');out=root/'gt_review_context';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
gt=load_gt(p['stop_frame_exclusive'],roi,p['gt']);xml=ET.parse(p['gt']).getroot()
name='E_short_recovery';ev=pd.read_csv(root/f'{name}_mot_events.csv');matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
records={x['frame']:x for x in map(json.loads,(root/f'{name}.jsonl').open())}
cap=cv2.VideoCapture(p['video']);audit=[]
def text(im,s,pos,color=(255,255,255),scale=.75):
    cv2.putText(im,s,pos,0,scale,(0,0,0),5,cv2.LINE_AA);cv2.putText(im,s,pos,0,scale,color,2,cv2.LINE_AA)
for number,e in enumerate(ev[ev.Type=='TRANSFER'].itertuples(),1):
    prev=matches[(matches.HId==e.HId)&(matches.FrameId<e.FrameId)].iloc[-1]
    a,b,fa,fb,tid=int(prev.OId),int(e.OId),int(prev.FrameId),int(e.FrameId),int(e.HId)
    boxes={}
    for gid in [a,b]:
        t=xml.find(f"track[@id='{gid}']");boxes[gid]={int(n.get('frame')):n.attrib for n in t if n.get('outside')!='1'}
    overlap=sorted(set(boxes[a])&set(boxes[b]))
    anchor=[next(g['xywhr'] for g in gt[f] if g['id']==gid) for f,gid in [(fa,a),(fb,b)]]
    pts=np.vstack([poly(x) for x in anchor]);center=(pts.min(0)+pts.max(0))/2
    w=max(1400,int(np.ptp(pts[:,0]))+450);h=max(850,int(np.ptp(pts[:,1]))+350)
    w=min(w,5120);h=min(h,2700);ox=int(np.clip(center[0]-w/2,0,5120-w));oy=int(np.clip(center[1]-h/2,0,2700-h))
    frames=[max(p['start_frame'],fa-15),fa,fb,min(p['stop_frame_exclusive']-1,fb+15)]
    panels=[]
    for n,f in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        crop=img[oy:oy+h,ox:ox+w].copy()
        for g in gt[f]:
            if g['id'] not in [a,b]:continue
            q=np.int32(poly(g['xywhr'])-[ox,oy]);cv2.polylines(crop,[q],True,(0,255,0),3)
            x,y=np.mean(q,axis=0).astype(int);pos=(int(np.clip(x-160,10,w-260)),int(np.clip(q[:,1].min()-55,40,h-40)))
            text(crop,f"GT {g['id']}",pos,(0,255,0),1.);cv2.line(crop,(pos[0]+60,pos[1]+8),tuple(q[0]),(0,255,0),2)
        for t in records[f]['tracks']:
            if int(t[5])!=tid:continue
            q=np.int32(poly(t[:5])-[ox,oy]);cv2.polylines(crop,[q],True,(0,0,255),2)
            x,y=np.mean(q,axis=0).astype(int);pos=(int(np.clip(x-130,10,w-300)),int(np.clip(q[:,1].max()+65,40,h-15)))
            text(crop,f'PRED {tid}',pos,(0,0,255),.9);cv2.line(crop,(pos[0]+80,pos[1]-25),tuple(q[2]),(0,0,255),2)
        canvas=np.zeros((h+90,w,3),np.uint8);canvas[90:]=crop
        text(canvas,f'{number}: GT{a} -> GT{b} | frame {f} | {f/p["fps"]:.3f}s',(15,32))
        text(canvas,'GREEN: GT labels | RED: prediction | same crop / native pixels',(15,68),scale=.65)
        cv2.imwrite(str(out/f'{number:02d}_GT{a}_GT{b}_frame{f}.jpg'),canvas);panels.append(canvas)
    image=out/f'{number:02d}_GT{a}_GT{b}_comparison.jpg';cv2.imwrite(str(image),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    item=dict(previous_gt=a,next_gt=b,prediction_id=tid,previous_match_frame=fa,transfer_frame=fb,
              seconds=fb/p['fps'],visible_ranges={gid:[min(ns),max(ns)] for gid,ns in boxes.items()},
              overlap_frames=len(overlap),overlap_examples=overlap[:5],previous_box=boxes[a][fa],next_box=boxes[b][fb],image=str(image))
    audit.append(item);print(json.dumps(item),flush=True)
cap.release();save(out/'audit.json',audit)
