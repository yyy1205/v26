import json,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np
root=Path('outputs/segment3_60_90_image_edge');out=root/'gt505_start';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());track=ET.parse(p['gt']).getroot().find("track[@id='505']")
nodes=sorted([n for n in track if n.tag=='box' and n.get('outside')!='1'],key=lambda n:int(n.get('frame')))
first=nodes[0];segment=next(n for n in nodes if int(n.get('frame'))>=p['start_frame'])
cap=cv2.VideoCapture(p['video']);details=[]
roi=json.loads(Path(p['detector']['roi']['path']).read_text(encoding='utf-8'))
from mixed_slice.roi import ROI
mask=ROI(p['detector']['roi'],5120,2700).mask
contours,_=cv2.findContours((mask>0).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
for label,node in [('first_annotation',first),('segment_start',segment)]:
    f=int(node.get('frame'));cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    x1,y1,x2,y2=[float(node.get(k)) for k in ('xtl','ytl','xbr','ybr')];x,y=(x1+x2)/2,(y1+y2)/2
    box=cv2.boxPoints(((x,y),(x2-x1,y2-y1),float(node.get('rotation',0))))
    vis=img.copy();cv2.drawContours(vis,contours,-1,(255,220,0),3)
    cv2.polylines(vis,[np.int32(box)],True,(0,0,255),7)
    cv2.circle(vis,(int(x),int(y)),65,(0,0,255),5)
    cv2.arrowedLine(vis,(max(80,int(x)-300),max(100,int(y)-250)),(int(x),int(y)),(0,0,255),7,tipLength=.12)
    full=cv2.resize(vis,(1536,810));canvas=np.zeros((870,1536,3),np.uint8);canvas[60:]=full
    cv2.putText(canvas,f'GT505 | {label} | frame {f} | {f/p["fps"]:.3f}s | RED: GT505; CYAN: ROI',(20,38),0,.75,(255,255,255),2)
    cv2.imwrite(str(out/f'{label}_overview.jpg'),canvas)
    ox=max(0,int(x)-260);oy=max(0,int(y)-180);crop=img[oy:min(2700,oy+360),ox:min(5120,ox+520)].copy()
    cv2.polylines(crop,[np.int32(box-[ox,oy])],True,(0,0,255),2)
    cv2.imwrite(str(out/f'{label}_crop.jpg'),cv2.resize(crop,None,fx=2,fy=2))
    details.append(dict(label=label,frame=f,seconds=f/p['fps'],center=[x,y],image_edge_distance=min(x,y,5119-x,2699-y),node=node.attrib))
cap.release();(out/'details.json').write_text(json.dumps(details,indent=2),encoding='utf-8');print(json.dumps(details,indent=2))
