"""Source-video review of ID395; never extrapolate GT beyond its annotations."""
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/scene2_0193_segment1_roi_v2_iou010'
OUT=RUN/'id395_visual_review'
OUT.mkdir(exist_ok=True)
p=json.loads((RUN/'protocol.json').read_text())
gt={34:{},77:{}}
for tr in ET.parse(ROOT/p['gt']).getroot().findall('track'):
    gid=int(tr.get('id'))
    if gid not in gt:continue
    for b in tr.findall('box'):
        if b.get('outside')=='1':continue
        f=int(b.get('frame'))
        if f>=1125:continue
        x1,y1,x2,y2=[float(b.get(k)) for k in ['xtl','ytl','xbr','ybr']]
        gt[gid][f]=[(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,np.deg2rad(float(b.get('rotation','0')))]
records={r['frame']:r for r in map(json.loads,(RUN/'F_full_recovery.jsonl').open())}
pred={f:t for f,r in records.items() for t in r['tracks'] if int(t[5])==395}
roi=json.loads((RUN/'roi_snapshot.json').read_text())['roi_polys_modes']
COLORS={34:(50,230,50),77:(255,220,30),395:(40,40,255)}

def text(img,s,xy,color=(255,255,255),scale=.75):
    cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),4,cv2.LINE_AA)
    cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)

def box(img,b,color,label,offset):
    pts=cv2.boxPoints(((float(b[0]),float(b[1])),(float(b[2]),float(b[3])),float(np.rad2deg(b[4])))).astype(np.int32)
    cv2.polylines(img,[pts],True,color,4,cv2.LINE_AA)
    center=np.array(b[:2]).astype(int)
    dest=center+offset
    cv2.arrowedLine(img,tuple(dest),tuple(center),color,3,tipLength=.07)
    text(img,label,tuple(dest+[-20,-10]),color,1.0)

def annotated(img,f):
    img=img.copy()
    for region in roi:
        cv2.polylines(img,[np.array(region['pts'],np.int32)],True,(0,190,220),2)
    for gid in (34,77):
        if f in gt[gid]:box(img,gt[gid][f],COLORS[gid],f'GT{gid}',np.array([-200,-110 if gid==34 else 110]))
    if f in pred:box(img,pred[f][:5],COLORS[395],'Pred ID395',np.array([-300,150]))
    return img

def phase(f):
    if f<=342:return 'ID395 follows GT34' if f in pred else 'ID395 temporarily has no output'
    if f<963:return 'ID395: NO OUTPUT'
    if f<=976:return 'ID395 now follows GT77'
    return 'ID395: NO OUTPUT again'

cap=cv2.VideoCapture(p['video'])
assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS)
assert abs(fps-25)<.01
writer=cv2.VideoWriter(str(OUT/'ID395_full_0-45s.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,800))
assert writer.isOpened()
chosen=[0,300,342,351,352,375,450,600,800,950,963,976]
exit_frames=[330,342,351,352,360,375,400,450]
recovery_frames=[925,950,962,963,970,976,977,983]
saved={}
rows=[]
for f in range(1125):
    ok,raw=cap.read()
    assert ok,f
    ann=annotated(raw,f)
    canvas=np.zeros((800,1920,3),np.uint8)
    canvas[:720,:1280]=cv2.resize(ann,(1280,720))
    crop=ann[1050:1500,3100:3840]
    canvas[:390,1280:1920]=cv2.resize(crop,(640,390))
    text(canvas,f'Frame {f:04d} | {f/25:.2f}s',(20,758),scale=.9)
    text(canvas,phase(f),(450,758),COLORS[395],.85)
    labels=[('RIGHT-SIDE CLOSE-UP',(255,255,255)),('Green: GT34 (original car)',COLORS[34]),
        ('Cyan: GT77 (different car)',COLORS[77]),('Red: actual ID395 output',COLORS[395]),
        ('Yellow: ROI boundary',(0,190,220)),('342 / 13.68s: last original output',(255,255,255)),
        ('352 / 14.08s: GT34 annotation ends',(255,255,255)),('463 / 18.52s: ID395 archived',(255,255,255)),
        ('963 / 38.52s: assigned to GT77',(255,255,255)),('No boxes extrapolated beyond GT.',(200,200,200))]
    for i,(s,c) in enumerate(labels):text(canvas,s,(1300,420+i*31),c,.58)
    writer.write(canvas)
    if f in set(chosen+exit_frames+recovery_frames):
        saved[f]=ann
    rows.append(dict(frame=f,seconds=f/25,id395_output=int(f in pred),gt34_annotated=int(f in gt[34]),
        gt77_annotated=int(f in gt[77]),status=phase(f)))
    if f%250==0:print('rendered',f,flush=True)
writer.release();cap.release()

def sheet(frames,name,region,width):
    cells=[]
    x1,y1,x2,y2=region
    height=round((y2-y1)*width/(x2-x1))
    for f in frames:
        cell=np.zeros((height+80,width,3),np.uint8)
        cell[:height]=cv2.resize(saved[f][y1:y2,x1:x2],(width,height))
        text(cell,f'Frame {f} | {f/25:.2f}s',(12,height+28),scale=.65)
        text(cell,'ID395 OUTPUT' if f in pred else 'ID395 NO OUTPUT',(12,height+58),COLORS[395],.65)
        cells.append(cell)
    cols=4 if len(frames)==8 else 3
    grid=np.vstack([np.hstack(cells[i:i+cols]) for i in range(0,len(cells),cols)])
    assert cv2.imwrite(str(OUT/name),grid)

sheet(chosen,'ID395_overview_12frames.jpg',(0,0,3840,2160),960)
sheet(exit_frames,'ID395_exit_closeup.jpg',(3150,1050,3840,1500),760)
sheet(recovery_frames,'ID395_recovery_closeup.jpg',(3150,1050,3840,1500),760)
with (OUT/'ID395_frame_status.csv').open('w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
check=cv2.VideoCapture(str(OUT/'ID395_full_0-45s.mp4'))
assert int(check.get(cv2.CAP_PROP_FRAME_COUNT))==1125
assert check.read()[0]
check.release()
print('DONE',OUT,flush=True)
