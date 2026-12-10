"""Render actual saved GT/predictions around the shared frame-814 transfer."""
import json
import cv2
import numpy as np
import pandas as pd
from run_fragment_ablation_30s import ROOT, load_gt, poly
from mixed_slice.roi import ROI

base=ROOT/'outputs/identity_recovery_slim1600r20_8d'
out=base/'corrected_gt134_135/transfer814'
out.mkdir(exist_ok=True)
p=json.loads((ROOT/'outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned/protocol.json').read_text())
roi=ROI(dict(path=p['roi'],mode='filter_only',feather=51,blur_kernel=101),p['width'],p['height'])
gt=load_gt(900,roi,out.parent/'mota_gt135_to134.xml')
pred={r['frame']:r['tracks'] for r in map(json.loads,(base/'recovery.jsonl').open())}
ev=pd.read_csv(out.parent/'recovery_mot_events.csv')
ev=ev[(ev.HId==242)&ev.Type.isin(['MATCH','SWITCH'])]
matched={int(r.FrameId):int(r.OId) for r in ev.itertuples()}
start,end=760,860
points=[t[:2] for f in range(start,end+1) for t in pred[f] if int(t[5])==242]
points += [g['xywhr'][:2] for f in range(start,end+1) for g in gt[f] if g['id'] in (480,155)]
pts=np.array(points)
lo=np.maximum(0,np.floor(pts.min(0)-180)).astype(int)
hi=np.minimum([p['width'],p['height']],np.ceil(pts.max(0)+180)).astype(int)
x,y=lo;w,h=hi-lo
scale=min(1.5,1000/w,650/h)
cw,ch=int(w*scale)//2*2,int(h*scale)//2*2
def draw(img,box,color,label):
    pts=poly(box)-lo
    cv2.polylines(img,[np.int32(pts)],True,color,2,cv2.LINE_AA)
    px,py=np.int32(pts.min(0));py=max(18,py)
    cv2.putText(img,label,(max(0,px),py-4),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2,cv2.LINE_AA)
cap=cv2.VideoCapture(p['video'])
cap.set(cv2.CAP_PROP_POS_FRAMES,start)
writer=cv2.VideoWriter(str(out/'transfer814_slow.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(cw,ch+90))
selected=[780,800,806,810,814,830]
panels=[]
for f in range(start,end+1):
    ok,img=cap.read();assert ok
    crop=img[y:y+h,x:x+w].copy()
    for g in gt[f]:
        if g['id'] in (480,155):draw(crop,g['xywhr'],(0,230,0) if g['id']==480 else (255,200,0),f"GT {g['id']}")
    for t in pred[f]:
        if int(t[5])==242:draw(crop,t[:5],(0,0,255),'Pred 242')
    crop=cv2.resize(crop,(cw,ch))
    canvas=np.zeros((ch+90,cw,3),np.uint8);canvas[90:]=crop
    for i,text in enumerate([f'Frame {f} | {f/p["fps"]:.3f}s | matched GT: {matched.get(f,"none")}',
                              'GREEN: GT480 | CYAN: GT155 | RED: prediction 242',
                              'Recovery ID242 = baseline ID93; playback 10 fps (~3x slow)']):
        cv2.putText(canvas,text,(10,23+i*26),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    writer.write(canvas)
    if f in selected:
        cv2.imwrite(str(out/f'frame_{f}.jpg'),canvas)
        panels.append(canvas)
    if f==814:
        cv2.rectangle(img,tuple(lo),tuple(hi),(0,0,255),5)
        cv2.imwrite(str(out/'overview814.jpg'),cv2.resize(img,(1536,810)))
cap.release();writer.release()
grid=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,6,2)])
cv2.imwrite(str(out/'comparison.jpg'),grid)
(out/'details.json').write_text(json.dumps(dict(frame_range=[start,end],crop=[int(x),int(y),int(w),int(h)],
    baseline_id=93,recovery_id=242,previous_gt=480,last_previous_match=806,new_gt=155,transfer_frame=814,
    note='Frames are zero-based. Only existing annotation boxes shown; no interpolation.'),indent=2))
print(out)
