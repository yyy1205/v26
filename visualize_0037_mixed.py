"""Review figures for frozen ROI experiment; no inference or metric changes."""
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from mixed_slice.core import read,assignment,rotated_iou

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/mixed_slices_0037_roi_recall');OUT=ROOT/'visual_review';OUT.mkdir(exist_ok=True)
FONT='C:/Windows/Fonts/msyh.ttc'
def label(image,lines,size=24):
    im=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im);font=ImageFont.truetype(FONT,size)
    for i,line in enumerate(lines):d.text((14,8+i*(size+10)),line,font=font,fill=(245,245,245))
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
def header(image,lines,height=100,size=24):
    bar=np.full((height,image.shape[1],3),35,np.uint8)
    return np.vstack([label(bar,lines,size),image])
def box(image,d,color,offset=(0,0),width=3):
    cv2.polylines(image,[(np.array(d['points'])-offset).astype(np.int32)],True,color,width)

m=read(ROOT/'manifest.json');layout=read(ROOT/'layout.json');frames=read(ROOT/'samples.json')['validation']
cap=cv2.VideoCapture(m['config']['video']);items=[];images={};counts={}
for f in frames:
    ref=read(ROOT/'reference_640'/f'{f:08d}.json')['detections'];trial=read(ROOT/'validation_trials'/f'{f:08d}_mixed.json')
    pred=trial['detections'];ious=np.array([[rotated_iou(a,b) for b in pred] for a in ref])
    geom=dict(assignment(ious,ious>=.5));used={p['reference_index'] for p in trial['report']['matches']}
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read()
    if not ok:raise RuntimeError(f)
    images[f]=frame;counts[f]=len(ref)-len(used)
    for i,d in enumerate(ref):
        if i in used:continue
        j=geom.get(i);changed=j is not None and pred[j]['cls']!=d['cls']
        neighbor=j if changed else (int(np.argmax(ious[i])) if len(pred) and float(ious[i].max())>.01 else None)
        items.append((f,i,d,pred[neighbor] if neighbor is not None else None,changed))
best=max(frames,key=lambda f:counts[f]);frame=images[best]
panels=[]
for name,title in [('fixed_640','640基准：66个窗口'),('mixed','最终布局：15个1280窗口')]:
    im=frame.copy();trial=read(ROOT/'validation_trials'/f'{best:08d}_{name}.json')
    for d in trial['detections']:box(im,d,(50,220,50),width=2)
    if name=='mixed':
        for f,i,d,p,changed in items:
            if f==best:box(im,d,(0,160,255) if changed else (0,0,255),width=5)
    im=cv2.resize(im,(1280,675));panels.append(header(im,[title,f'帧 {best} | 时间 {best/m["fps"]:.2f}s | 同类别未匹配 {trial["report"]["reference_count"]-trial["report"]["matched"]}'],90))
comparison=np.hstack(panels)
comparison=header(comparison,['同一帧对比：绿色=检测框；红色=不限类别仍未匹配的基准框；橙色=类别发生变化','最终布局没有补充960/640窗口。红框不等于人工确认的真实漏车。'],100,28)
cv2.imwrite(str(OUT/'comparison_640_vs_selected.jpg'),comparison)

im=frame.copy()
for k,w in enumerate(layout['windows'],1):
    cv2.rectangle(im,(w['x'],w['y']),(w['x']+w['valid_w']-1,w['y']+w['valid_h']-1),(255,180,0),5)
    cv2.putText(im,str(k),(w['x']+20,w['y']+65),cv2.FONT_HERSHEY_SIMPLEX,2,(255,180,0),4)
im=cv2.resize(im,(1600,844));im=header(im,['最终冻结布局：15 × 1280，模型输入统一640 × 640','仍覆盖整图；本轮未形成多尺寸混合布局。'],100,26)
cv2.imwrite(str(OUT/'selected_layout.jpg'),im)

overview=images[frames[0]].copy();tiles=[]
for number,(f,i,d,p,changed) in enumerate(items,1):
    x,y=d['xywhr'][:2];image=images[f];h,w=image.shape[:2]
    cx=int(np.clip(x-180,0,w-360));cy=int(np.clip(y-115,0,h-230));tile=image[cy:cy+230,cx:cx+360].copy()
    if p:box(tile,p,(255,255,0),(cx,cy),2)
    color=(0,160,255) if changed else (0,0,255)
    box(tile,d,color,(cx,cy),3)
    a,b=sorted(d['xywhr'][2:4],reverse=True)
    tile=header(tile,[f'#{number} 帧{f} / {f/m["fps"]:.2f}s',('类别变化' if changed else '几何未匹配')+f' | 框 {a:.0f}×{b:.0f}px'],76,19)
    tiles.append(tile)
    cv2.circle(overview,(round(x),round(y)),18,color,4)
    cv2.putText(overview,str(number),(round(x)+18,round(y)-6),cv2.FONT_HERSHEY_SIMPLEX,1,color,3)
for page,start in enumerate(range(0,len(tiles),12),1):
    cells=tiles[start:start+12];cells += [np.zeros_like(tiles[0])]*((-len(cells))%4)
    image=np.vstack([np.hstack(cells[k:k+4]) for k in range(0,len(cells),4)])
    image=header(image,[f'局部图 第{page}页：红色=基准未匹配框；橙色=类别变化；青色=重叠最大的检测框','青框仅供核查，不代表通过匹配；每图使用目标实际帧，编号对应位置总览。'],95,23)
    cv2.imwrite(str(OUT/f'unmatched_crops_{page}.jpg'),image)
overview=cv2.resize(overview,(1920,1012));overview=header(overview,['20个验证帧的25个同类别未匹配位置汇总：21个几何未匹配 + 4个类别变化','底图仅用于位置参照，编号目标来自不同时间，不代表同一帧同时出现。'],100,26)
cv2.imwrite(str(OUT/'unmatched_locations.jpg'),overview)
cap.release();print('Saved',OUT,'representative frame',best,'items',len(items))
