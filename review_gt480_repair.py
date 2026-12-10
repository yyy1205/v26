"""Inspect every corrected frame against raw video, without predicted boxes."""
import json,cv2,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
base=Path('outputs/identity_recovery_slim1600r20_8d')
out=base/'corrected_gt_v3';out.mkdir(exist_ok=True)
before=ET.parse(base/'corrected_gt_v2/mota_corrected_v2.xml').getroot().find("track[@id='480']")
after=ET.parse(out/'mota_corrected_v3.xml').getroot().find("track[@id='480']")
old={int(n.get('frame')):n for n in before};new={int(n.get('frame')):n for n in after}
p=json.loads(Path('outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned/protocol.json').read_text())
cap=cv2.VideoCapture(p['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,796)
panels=[];writer=cv2.VideoWriter(str(out/'gt480_repair_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(640,320))
for f in range(796,815):
    ok,img=cap.read();assert ok
    node=new[f];x1,y1,x2,y2=[float(node.get(k)) for k in ['xtl','ytl','xbr','ybr']]
    cx,cy=(x1+x2)/2,(y1+y2)/2
    ox,oy=int(cx)-160,int(cy)-65
    crop=img[oy:oy+130,ox:ox+320].copy()
    for lookup,color in [(old,(0,0,255)),(new,(0,255,0))]:
        b=lookup.get(f)
        if b is None or b.get('outside')=='1':continue
        x,y,xx,yy=[float(b.get(k)) for k in ['xtl','ytl','xbr','ybr']]
        poly=cv2.boxPoints((((x+xx)/2-ox,(y+yy)/2-oy),(xx-x,yy-y),float(b.get('rotation'))))
        cv2.polylines(crop,[poly.astype(np.int32)],True,color,1,cv2.LINE_AA)
    canvas=np.zeros((320,640,3),np.uint8);canvas[60:]=cv2.resize(crop,(640,260))
    cv2.putText(canvas,f'Frame {f}: GREEN repaired GT / RED old GT',(10,22),0,.48,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(canvas,'GT keyframe interpolation 796 -> 814; no predictions',(10,44),0,.45,(255,255,255),1,cv2.LINE_AA)
    writer.write(canvas);panels.append(canvas)
writer.release();cap.release()
panels.append(np.zeros_like(panels[0]))
for page in range(2):
    group=panels[page*10:(page+1)*10]
    grid=np.vstack([np.hstack(group[i:i+2]) for i in range(0,10,2)])
    cv2.imwrite(str(out/f'gt480_repair_sheet{page+1}.jpg'),grid)
