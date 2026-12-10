"""Render saved detections from the selected 1600/25% experiment."""
import json
from pathlib import Path
import cv2
import numpy as np

root = Path('outputs/extended_1440_1600_full_pipeline_100')
out = root/'visualizations'
out.mkdir(exist_ok=True)
protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
cap = cv2.VideoCapture(protocol['config']['video'])
fps = cap.get(cv2.CAP_PROP_FPS)
colors = {0:(70,230,70), 1:(40,170,255), 2:(255,210,40)}
names = {0:'car',1:'truck',2:'bus'}
thumbs=[]
records=[]
for frame_id in [15,973,2250,3527]:
    entry=json.loads((root/'frames'/f'{frame_id:06d}_L1600_R25.json').read_text(encoding='utf-8'))
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id)
    ok,frame=cap.read()
    if not ok: raise RuntimeError(frame_id)
    for d in entry['predictions']:
        pts=np.rint(d['points']).astype(np.int32)
        color=colors[d['cls']]
        cv2.polylines(frame,[pts],True,color,3,cv2.LINE_AA)
        x,y=pts[np.argmin(pts[:,1])]
        label=f"{names[d['cls']]} {d['conf']:.2f}"
        font=.58
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,font,1)
        x=int(np.clip(x,0,frame.shape[1]-tw-6));y=max(th+6,int(y)-4)
        cv2.rectangle(frame,(x,y-th-4),(x+tw+4,y+base),color,-1)
        cv2.putText(frame,label,(x+2,y-2),cv2.FONT_HERSHEY_SIMPLEX,font,(15,15,15),1,cv2.LINE_AA)
    banner=np.full((110,frame.shape[1],3),25,np.uint8)
    text=f"Frame {frame_id} | {frame_id/fps:.2f}s | 1600 x 1600 slices | overlap 25% | batch 8 | detections {len(entry['predictions'])}"
    cv2.putText(banner,text,(35,45),cv2.FONT_HERSHEY_SIMPLEX,1.15,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(banner,'Full postprocessing | input conf 0.30 | network input 640 | car: green / truck: orange / bus: cyan',(35,88),cv2.FONT_HERSHEY_SIMPLEX,.92,(220,220,220),2,cv2.LINE_AA)
    canvas=np.vstack([banner,frame])
    path=out/f'frame_{frame_id:06d}_1600_r25.jpg'
    cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
    thumbs.append(cv2.resize(canvas,(1536,843),interpolation=cv2.INTER_AREA))
    records.append({'frame':frame_id,'seconds':frame_id/fps,'detections':len(entry['predictions']),'image':str(path)})
cap.release()
sheet=np.vstack([np.hstack(thumbs[:2]),np.hstack(thumbs[2:])])
cv2.imwrite(str(out/'overview_4_frames.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
(out/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records,indent=2))
