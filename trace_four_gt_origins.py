import json,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np
root=Path('outputs/segment3_60_90_image_edge');out=root/'four_gt_origins';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());xml=ET.parse(p['gt']).getroot()
records={r['frame']:r for r in map(json.loads,Path('outputs/segment3_60_90_ablation/C_ios_area.jsonl').open())}
cap=cv2.VideoCapture(p['video']);report={}
for gid,tid in [(527,1207),(448,1386),(275,1432),(285,1471)]:
    nodes=[n for n in xml.find(f"track[@id='{gid}']") if n.tag=='box' and n.get('outside')!='1']
    hist=[(f,t) for f,r in records.items() for t in r['tracks'] if int(t[5])==tid]
    first=int(nodes[0].get('frame'));f0=hist[0][0];box=hist[0][1]
    report[gid]=dict(first_gt=nodes[0].attrib,first_track_frame=f0,first_track_box=box,history=[dict(frame=f,box=t[:5]) for f,t in hist[:5]])
    frames=sorted(set([max(1799,f0-k) for k in (80,60,40,30,20,15,10,5,2,0)]+[first,first+10]))
    # Same fixed scene crop across the strip, including the image edge.
    y0=1530 if box[1]>1500 else 1080
    panels=[]
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        crop=img[y0:y0+300,:760].copy()
        for i,d in enumerate(records[f]['detections']):
            x,y,w,h,a=d['xywhr']
            if x<760 and y0<y<y0+300:
                pts=cv2.boxPoints(((x,y-y0),(w,h),np.degrees(a))).astype(np.int32)
                cv2.polylines(crop,[pts],True,(255,160,0),1)
                cv2.putText(crop,f'{d["conf"]:.2f}',(int(x),int(y-y0)-20),0,.35,(255,160,0),1)
        for t in records[f]['tracks']:
            if int(t[5])==tid:
                pts=cv2.boxPoints(((t[0],t[1]-y0),(t[2],t[3]),np.degrees(t[4]))).astype(np.int32)
                cv2.polylines(crop,[pts],True,(0,0,255),2)
        panel=np.zeros((335,760,3),np.uint8);panel[35:]=crop
        cv2.putText(panel,f'GT{gid} baseline ID{tid} | frame {f} / {f/p["fps"]:.2f}s',(10,24),0,.6,(255,255,255),1)
        panels.append(panel)
    while len(panels)%2:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(out/f'gt{gid}_contact.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
cap.release();(out/'trace.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
