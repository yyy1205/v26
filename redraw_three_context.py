import json
from pathlib import Path
import cv2,numpy as np
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI
root=Path('outputs/segment4_90_120_ablation');out=root/'gt_review_context';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],5120,2700),p['gt'])
cap=cv2.VideoCapture(p['video'])
def text(im,s,pos,color,size=.75):
    cv2.putText(im,s,pos,0,size,(0,0,0),5,cv2.LINE_AA);cv2.putText(im,s,pos,0,size,color,2,cv2.LINE_AA)
for name,old,new,tid,fa,fb in [('F_full_recovery',474,283,848,2724,2753),('F_full_recovery',253,306,818,3135,3528),('E_short_recovery',224,306,701,3506,3544)]:
    records={r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())};panels=[]
    for n,f in enumerate([max(p['start_frame'],fa-30),fa,fb,min(fb+15,p['stop_frame_exclusive']-1)]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        target=old if n<2 else new
        gs=[g for g in gt[f] if g['id']==target];ts=[t for t in records[f]['tracks'] if int(t[5])==tid]
        points=[poly(g['xywhr']) for g in gs]+[poly(t[:5]) for t in ts]
        if not points:continue
        pts=np.vstack(points);center=(pts.min(0)+pts.max(0))/2
        width=max(2000,int(np.ptp(pts[:,0]))+300);height=max(1200,int(np.ptp(pts[:,1]))+250)
        width=min(width,5120);height=min(height,2700)
        ox=int(np.clip(center[0]-width/2,0,5120-width));oy=int(np.clip(center[1]-height/2,0,2700-height))
        crop=img[oy:oy+height,ox:ox+width].copy()
        for g in gs:
            q=np.int32(poly(g['xywhr'])-[ox,oy]);cv2.polylines(crop,[q],True,(0,255,0),3)
            anchor=q.mean(0).astype(int);pos=(max(10,min(width-300,int(anchor[0])-180)),max(40,int(q[:,1].min())-45))
            text(crop,f"GT ID {g['id']}",pos,(0,255,0));cv2.line(crop,(pos[0]+70,pos[1]+8),tuple(q[0]),(0,255,0),2)
        for t in ts:
            q=np.int32(poly(t[:5])-[ox,oy]);cv2.polylines(crop,[q],True,(0,0,255),2)
            anchor=q.mean(0).astype(int);pos=(max(10,min(width-300,int(anchor[0])-130)),min(height-20,int(q[:,1].max())+45))
            text(crop,f'PRED ID {tid}',pos,(0,0,255));cv2.line(crop,(pos[0]+70,pos[1]-22),tuple(q[2]),(0,0,255),2)
        crop=cv2.resize(crop,(2000,1200));canvas=np.zeros((1280,2000,3),np.uint8);canvas[80:]=crop
        text(canvas,f'{name}: GT{old} -> GT{new} | Frame {f} ({f/p["fps"]:.3f}s)',(15,28),(255,255,255),.65)
        text(canvas,'GREEN: annotated GT | RED: prediction | '+('PRED absent' if not ts else f'PRED {tid}'),(15,62),(255,255,255),.65)
        cv2.imwrite(str(out/f'GT{old}_{n+1}_frame{f}.jpg'),canvas);panels.append(canvas)
    cv2.imwrite(str(out/f'GT{old}_comparison.jpg'),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    # Same-time overview makes the spatial relationship explicit, with both GT IDs.
    f=fa;cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    for g in gt[f]:
        if g['id'] not in (old,new):continue
        q=np.int32(poly(g['xywhr']));cv2.polylines(img,[q],True,(0,255,0),6)
        x,y=map(int,g['xywhr'][:2]);cv2.circle(img,(x,y),100,(0,255,255),5)
        text(img,f"GT {g['id']}",(max(10,min(4700,x-150)),max(80,y-140)),(0,255,0),2)
    for t in records[f]['tracks']:
        if int(t[5])==tid:
            cv2.polylines(img,[np.int32(poly(t[:5]))],True,(0,0,255),4)
            x,y=map(int,t[:2]);text(img,f'PRED {tid}',(max(10,min(4700,x-150)),min(2650,y+140)),(0,0,255),2)
    cv2.imwrite(str(out/f'GT{old}_same_frame_overview.jpg'),img)
    print(old,flush=True)
cap.release()
