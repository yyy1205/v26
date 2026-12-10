# -*- coding: utf-8 -*-
"""Review candidate hard errors and soft deficits against saved dual-grid references."""
import os,sys,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import cv2
import numpy as np
from mixed_slice.core import read
from audit_slicing_detection_errors import matrix,human_pairs,audit
BASE=ROOT/'outputs/scene2_0193_roi_v2_soft085_lambda04_20261209'
OUT=BASE/'dualgrid_reference_error_review';OUT.mkdir(exist_ok=True)
cfg=read(BASE/'config.json');cap=cv2.VideoCapture(cfg['video']);w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5)
schemes=['L800_R15','L640_R15'];cards={s:{'FN':[],'FP':[]} for s in schemes};events=[];soft_counts={s:Counter() for s in schemes}
classes=['car','truck','bus']
def poly(d):
    x,y,bw,bh,r=d['xywhr'];return cv2.boxPoints(((float(x),float(y)),(float(bw),float(bh)),float(np.degrees(r))))
for f in read(BASE/'samples.json')['calibration']:
    ref=read(BASE/'references'/f'{f:06d}.json')['reliable'];image=None
    for scheme in schemes:
        pred=read(BASE/'calibration/frames'/f'{f:06d}_{scheme}.json')['predictions']
        mat=matrix(pred,ref);pairs=human_pairs(pred,ref,mat);pt,nt,_=audit(pred,ref,mat,pairs)
        soft_counts[scheme].update(reference=len(ref),detections=len(pred),TP=len(pairs),FP=len(pt),FN=len(nt))
        soft_counts[scheme]['hard_matched_below_soft_full_085']+=sum(int(mat[i,j]<.85) for i,j in pairs.items())
        if not pt and not nt:continue
        if image is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read();assert ok
        for typ,errors,objects in [('FN',nt,ref),('FP',pt,pred)]:
            for idx,kind in errors.items():
                obj=objects[idx];p=poly(obj);center=p.mean(0);side=max(280,int(np.ptp(p,axis=0).max()+140));side=min(side,w,h)
                x0=max(0,min(w-side,int(center[0]-side/2)));y0=max(0,min(h-side,int(center[1]-side/2)))
                raw=image[y0:y0+side,x0:x0+side].copy();left=raw.copy();right=raw.copy()
                def draw(canvas,d,color,thick):
                    pts=poly(d)-[x0,y0]
                    if pts[:,0].max()<0 or pts[:,1].max()<0 or pts[:,0].min()>side or pts[:,1].min()>side:return
                    cv2.polylines(canvas,[pts.astype(np.int32)],True,color,thick,cv2.LINE_AA)
                overlaps=mat[:,idx] if typ=='FN' else mat[idx];other=pred if typ=='FN' else ref
                best=int(overlaps.argmax()) if len(other) else None;best_iou=float(overlaps[best]) if best is not None else 0
                same=[float(overlaps[k]) for k,d in enumerate(other) if d['cls']==obj['cls']]
                color=(0,220,255) if typ=='FN' else (0,70,255)
                for d in ref:draw(left,d,(60,220,60),1)
                for d in pred:draw(right,d,(255,210,30),1)
                if typ=='FN':
                    draw(left,obj,(60,220,60),3)
                    if best is not None and best_iou>0:draw(right,other[best],(255,210,30),3)
                else:
                    draw(right,obj,color,3)
                    if best is not None and best_iou>0:draw(left,other[best],(60,220,60),3)
                num=len(cards[scheme][typ])+1;card=np.full((640,960,3),24,np.uint8)
                card[150:630,:480]=cv2.resize(left,(480,480));card[150:630,480:]=cv2.resize(right,(480,480))
                if typ=='FN':
                    projected=(p-[x0,y0])*480/side+[480,150]
                    for a,b in zip(projected,np.roll(projected,-1,axis=0)):
                        length=float(np.linalg.norm(b-a))
                        for offset in np.arange(0,length,16):
                            start=a+(b-a)*offset/max(length,1)
                            end=a+(b-a)*min(offset+8,length)/max(length,1)
                            cv2.line(card,tuple(start.astype(int)),tuple(end.astype(int)),color,2,cv2.LINE_AA)
                target_source='REFERENCE' if typ=='FN' else 'DETECTION'
                other_source='DETECTION' if typ=='FN' else 'REFERENCE'
                other_text=(classes[other[best]['cls']]+f' (IoU {best_iou:.3f})') if best is not None and best_iou>0 else 'no overlapping box'
                texts=[f'{scheme} | {typ} #{num:03d} | frame {f} | {f/fps:.2f} s',
                       f'ARROW TARGET: {target_source} class={classes[obj["cls"]]}'+(f' conf={obj["conf"]:.3f}' if typ=='FP' else ''),
                       f'Nearest {other_source}: {other_text}',
                       f'Best same-class IoU: {max(same,default=0):.3f} | Match threshold: 0.500',
                       'LEFT: reference (green) | RIGHT: detection (cyan) | '+('FN: dashed guide' if typ=='FN' else 'FP: red box')]
                for k,t in enumerate(texts):cv2.putText(card,t,(12,26+k*28),cv2.FONT_HERSHEY_SIMPLEX,.62,color if k==1 else (240,240,240),1,cv2.LINE_AA)
                target_center=(center-[x0,y0])*480/side+[480,150]
                cv2.rectangle(card,(490,158),(565,198),(24,24,24),-1)
                cv2.putText(card,typ,(500,188),cv2.FONT_HERSHEY_SIMPLEX,.85,color,2,cv2.LINE_AA)
                cv2.arrowedLine(card,(530,205),tuple(target_center.astype(int)),color,2,cv2.LINE_AA,tipLength=.08)
                folder=OUT/scheme/'crops';folder.mkdir(parents=True,exist_ok=True);name=f'{typ}_{num:03d}_frame{f:06d}.jpg';cv2.imwrite(str(folder/name),card)
                cards[scheme][typ].append(card)
                events.append(dict(scheme=scheme,type=typ,number=num,frame=f,seconds=f/fps,kind=kind,target=obj,best_iou=best_iou,best_same_class_iou=max(same,default=0),nearest_other=other[best] if best is not None else None,image=f'{scheme}/crops/{name}'))
    print(f'frame {f}',flush=True) if f==read(BASE/'samples.json')['calibration'][-1] else None
cap.release()
pages=[]
for scheme,types in cards.items():
    for typ,items in types.items():
        for start in range(0,len(items),8):
            sheet=np.full((2560,1920,3),24,np.uint8)
            for k,card in enumerate(items[start:start+8]):sheet[k//2*640:(k//2+1)*640,k%2*960:(k%2+1)*960]=card
            name=f'{scheme}/{typ}_overview_{start//8+1:02d}.jpg';cv2.imwrite(str(OUT/name),sheet);pages.append(name)
body=['<!doctype html><meta charset="utf-8"><title>Dual-grid reference errors</title><style>body{background:#181818;color:#eee;font-family:Arial;max-width:1400px;margin:auto}img{max-width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}a{color:#8cf}</style>', '<h1>以640双网格共识为参考：800＋15% / 640＋15%</h1><p>来源：排除ROI外切片的原实验，100帧标定集。参考是640＋25%原网格与错位网格同类IoU&gt;0.8共识，非人工GT。硬匹配：按置信度顺序、同类旋转IoU≥0.5、一对一。黄色FN：未匹配参考；红色FP：未匹配检测。绿色R：参考；青色D：候选检测。FP可能是参考漏检，FN可能是参考误检，不能直接视为真实错误。软评分IoU 0.5–0.85连续计分，以下整数FN/FP不等于软评分损失。</p>']
for scheme in schemes:
    body.append(f'<h2>{scheme}</h2><pre>{json.dumps(dict(soft_counts[scheme]),ensure_ascii=False,indent=2)}</pre>')
    for typ in ['FN','FP']:
        body.append(f'<h3>{typ}</h3><div class="grid">')
        for e in events:
            if e['scheme']==scheme and e['type']==typ:body.append(f'<a href="{e["image"]}"><img loading="lazy" src="{e["image"]}"></a>')
        body.append('</div>')
(OUT/'index.html').write_text('\n'.join(body),encoding='utf8')
summary={s:dict(soft_counts[s]) for s in schemes}
for s in schemes:summary[s]['error_types']={t:dict(Counter(e['kind'] for e in events if e['scheme']==s and e['type']==t)) for t in ['FN','FP']}
(OUT/'errors.json').write_text(json.dumps(dict(summary=summary,events=events,pages=pages),ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(summary,ensure_ascii=False),flush=True)
