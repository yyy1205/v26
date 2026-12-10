"""Compare shared GT ID switches on original frames; no detector rerun."""
from pathlib import Path
import json
import cv2
import numpy as np
from eval_mot import parse_gt, parse_pred

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs/yolo26-obb_20260805_192534'
NEW=ROOT/'outputs/yolo26-obb_20261115_212025'
OUT=NEW/'idsw_comparison'
OUT.mkdir(exist_ok=True)
events8=json.loads((OLD/'evaluation_5120_20261115/idsw_events.json').read_text())
events12=json.loads((NEW/'evaluation_5120_20261116/idsw_events.json').read_text())
common=sorted({e[1] for e in events8}&{e[1] for e in events12})
gt=parse_gt(r'D:\ultralytics-8.1.41\outputs\v8e53-2condence_20260521_150313\mota.xml')
preds=[parse_pred(str(p/'cvat_eval.txt')) for p in [OLD,NEW]]
cap=cv2.VideoCapture(r'E:\DJI\sgybw\video2\DJI_20250302041036_0037_D.MP4')
assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS)
W,H=500,330
colors=[(0,180,255),(230,80,230)]
def text(im,s,x,y,color=(240,240,240),scale=.6):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

def panel(frame,f,gid,model,event,bounds):
    x0,y0=bounds
    crop=frame[y0:y0+H,x0:x0+W].copy()
    im=np.zeros((H+58,W,3),np.uint8);im[58:]=crop
    for tid,pts in preds[model].get(f+1,[]):
        center=pts.mean(axis=0)
        if not (x0-50<center[0]<x0+W+50 and y0-50<center[1]<y0+H+50):continue
        highlight=tid in event[2:]
        color=colors[model] if highlight else (140,140,140)
        pp=np.rint(pts-[x0,y0]+[0,58]).astype(np.int32)
        cv2.polylines(im,[pp],True,color,2 if highlight else 1,cv2.LINE_AA)
        pos=pp.min(axis=0)
        text(im,f'ID {tid}',int(np.clip(pos[0],2,W-85)),int(np.clip(pos[1]-5,76,H+46)),color,.52)
    for row in gt.get(f,[]):
        if row[0]!=gid:continue
        _,cx,cy,w,h,a=row
        pp=np.rint(cv2.boxPoints(((cx,cy),(w,h),a))-[x0,y0]+[0,58]).astype(np.int32)
        # GT corners instead of full outline keep prediction outline readable.
        for corner in pp:cv2.circle(im,tuple(corner),4,(80,255,80),-1,cv2.LINE_AA)
    text(im,f'{8 if model==0 else 12}D | GT frame {f} | output {f+1}',10,21)
    text(im,f'Switch @GT {event[0]}: {event[2]} -> {event[3]}',10,46,colors[model],.55)
    return im

lines=['# IDSW 同车对比','', 'GT 编号来自同一 mota.xml；GT帧从0开始，输出帧=GT帧+1。绿色角点为目标GT；橙色为8维相关预测框，紫色为12维相关预测框，灰色为附近其他预测框。两行使用同一原始帧、同一裁剪区域。','', '| GT车辆 | 8维：GT帧 / ID变化 | 12维：GT帧 / ID变化 |','|---|---|---|']
for gid in common:
    a=next(e for e in events8 if e[1]==gid);b=next(e for e in events12 if e[1]==gid)
    last_old=[max(k-1 for k,v in preds[m].items() if k-1<e[0] and any(t==e[2] for t,_ in v)) for m,e in enumerate([a,b])]
    frames=[min(last_old),min(a[0],b[0])-1,min(a[0],b[0]),max(a[0],b[0])]
    target=next(r for r in gt[frames[2]] if r[0]==gid)
    earlier=[pts.mean(axis=0) for m,e in enumerate([a,b]) for tid,pts in preds[m].get(frames[0]+1,[]) if tid==e[2]]
    anchor=(np.asarray(target[1:3])+np.mean(earlier,axis=0))/2 if earlier else np.asarray(target[1:3])
    x0=int(np.clip(anchor[0]-W/2,0,5120-W));y0=int(np.clip(anchor[1]-H/2,0,2700-H))
    columns=[]
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read();assert ok
        columns.append(np.vstack([panel(frame,f,gid,0,a,(x0,y0)),panel(frame,f,gid,1,b,(x0,y0))]))
    body=np.hstack(columns)
    header=np.zeros((66,body.shape[1],3),np.uint8)
    text(header,f'Same vehicle: GT {gid} | 8D (top) vs 12D (bottom)',16,25,scale=.8)
    text(header,'Green corners = target GT | orange = 8D IDs | purple = 12D IDs | Different detector weights',16,52,scale=.65)
    name=f'GT{gid}_comparison.jpg'
    assert cv2.imwrite(str(OUT/name),np.vstack([header,body]))
    # Synchronized clips include the preceding/following 0.7 seconds.
    writer=cv2.VideoWriter(str(OUT/f'GT{gid}_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(W*2,H+58))
    assert writer.isOpened()
    start=max(0,min(last_old)-8);end=max(a[0],b[0])+20
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    for f in range(start,end+1):
        ok,frame=cap.read();assert ok
        writer.write(np.hstack([panel(frame,f,gid,0,a,(x0,y0)),panel(frame,f,gid,1,b,(x0,y0))]))
    writer.release()
    lines.append(f'| {gid} | {a[0]} / {a[2]} → {a[3]} | {b[0]} / {b[2]} → {b[3]} |')
    print('Saved',name,flush=True)
lines.extend(['','仅8维出现IDSW的GT：30、534（534切换2次）；仅12维：298。','', '不同预测ID并不代表不同GT车辆。共同事件发生时间接近，但仅凭共同编号不证明错误机制相同。检测权重不同，不能单独归因于状态维度。'])
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
cap.release()
