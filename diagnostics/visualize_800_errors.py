"""Render all cached validation FP/FN against the exact original GT matcher."""
import sys, os, json, html
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import cv2
import numpy as np
from mixed_slice.core import read
from mixed_slice.roi import ROI
from run_fragment_ablation_30s import load_gt
from audit_slicing_detection_errors import matrix,human_pairs,audit

BASE=ROOT/'outputs/scene2_0193_roi_v2_soft085_lambda04_20261209'
OUT=BASE/'800r15_error_review'; OUT.mkdir(exist_ok=True)
(OUT/'crops').mkdir(exist_ok=True)
cfg=read(BASE/'config.json'); cap=cv2.VideoCapture(cfg['video'])
w,h=int(cap.get(3)),int(cap.get(4)); fps=cap.get(5)
roi=ROI(cfg['roi'],w,h); gt=load_gt(int(cap.get(7)),roi,BASE/'inputs/mota02.xml')
events=[]; cards={'FN':[],'FP':[]}; classes=['car','truck','bus']

def poly(d):
    x,y,bw,bh,r=d['xywhr']
    return cv2.boxPoints(((float(x),float(y)),(float(bw),float(bh)),float(np.degrees(r))))

for f in read(BASE/'samples.json')['validation']:
    pred=read(BASE/'validation/frames'/f'{f:06d}_L800_R15.json')['predictions']
    targets=gt[f]; mat=matrix(pred,targets); pairs=human_pairs(pred,targets,mat)
    pt,nt,_=audit(pred,targets,mat,pairs)
    if not pt and not nt: continue
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,frame=cap.read(); assert ok
    for typ,errors,objects in [('FN',nt,targets),('FP',pt,pred)]:
        for idx,kind in errors.items():
            obj=objects[idx]; p=poly(obj); center=p.mean(0)
            side=max(260,int(np.ptp(p,axis=0).max()+130))
            x0=max(0,min(w-side,int(center[0]-side/2))); y0=max(0,min(h-side,int(center[1]-side/2)))
            side=min(side,w-x0,h-y0)
            raw=frame[y0:y0+side,x0:x0+side].copy(); overlay=raw.copy()
            def draw(d,color,thick,label):
                pts=poly(d)-[x0,y0]
                if pts[:,0].max()<0 or pts[:,1].max()<0 or pts[:,0].min()>side or pts[:,1].min()>side:return
                cv2.polylines(overlay,[pts.astype(np.int32)],True,color,thick,cv2.LINE_AA)
                pos=pts.min(0).astype(int); cv2.putText(overlay,label,(max(0,int(pos[0])),max(12,int(pos[1])-3)),cv2.FONT_HERSHEY_SIMPLEX,.34,color,1,cv2.LINE_AA)
            for j,d in enumerate(targets):draw(d,(60,220,60),1,'G:'+classes[d['cls']])
            for i,d in enumerate(pred):draw(d,(255,210,30),1,'D:'+classes[d['cls']])
            draw(obj,(0,0,255) if typ=='FP' else (0,220,255),3,typ+':'+classes[obj['cls']])
            card=np.full((400,640,3),24,np.uint8)
            card[65:385,:320]=cv2.resize(raw,(320,320));card[65:385,320:]=cv2.resize(overlay,(320,320))
            num=len(cards[typ])+1
            title=f'{typ} {num:02d} | frame {f} | {f/fps:.2f}s | {classes[obj["cls"]]}'
            cv2.putText(card,title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),1,cv2.LINE_AA)
            detail=kind+(f' conf={obj["conf"]:.3f}' if typ=='FP' else '')
            cv2.putText(card,detail,(8,44),cv2.FONT_HERSHEY_SIMPLEX,.4,(220,220,220),1,cv2.LINE_AA)
            cv2.putText(card,'Original                         GT green / Detection cyan',(8,60),cv2.FONT_HERSHEY_SIMPLEX,.38,(220,220,220),1,cv2.LINE_AA)
            name=f'{typ}_{num:03d}_frame{f:06d}.jpg';cv2.imwrite(str(OUT/'crops'/name),card)
            other=pred if typ=='FN' else targets
            overlaps=mat[:,idx] if typ=='FN' else mat[idx]
            nearest=int(overlaps.argmax()) if len(other) else None
            events.append(dict(type=typ,number=num,frame=f,seconds=f/fps,kind=kind,target=obj,best_other_iou=float(overlaps[nearest]) if nearest is not None else 0,nearest_other=other[nearest] if nearest is not None else None,image='crops/'+name))
            cards[typ].append(card)
cap.release()
assert len(cards['FN'])==32 and len(cards['FP'])==64
pages=[]
for typ,items in cards.items():
    for start in range(0,len(items),8):
        sheet=np.full((1600,1280,3),24,np.uint8)
        for k,card in enumerate(items[start:start+8]):sheet[k//2*400:(k//2+1)*400,k%2*640:(k%2+1)*640]=card
        name=f'{typ}_overview_{start//8+1:02d}.jpg';cv2.imwrite(str(OUT/name),sheet);pages.append(name)
summary={typ:dict(Counter(e['kind'] for e in events if e['type']==typ)) for typ in cards}
(OUT/'errors.json').write_text(json.dumps(dict(summary=summary,events=events),ensure_ascii=False,indent=2),encoding='utf8')
body=['<!doctype html><meta charset="utf-8"><title>800+15% FP FN review</title><style>body{background:#181818;color:#eee;font-family:Arial;max-width:1400px;margin:auto}img{max-width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}a{color:#8cf}</style>', '<h1>800＋15%：32 FN / 64 FP</h1><p>排除 ROI 外切片的原实验；100 帧验证集。每项左侧原图、右侧叠框。绿色：人工 GT；青色：检测；黄色粗框：FN；红色粗框：FP。类别一致、旋转 IoU≥0.5 一对一匹配。数字为逐帧实例，不是独立车辆数。FP 仅表示未匹配人工 GT，不能据此断定画面中没有车辆。</p>']
for typ in ['FN','FP']:
    body.append(f'<h2>{typ}</h2><div class="grid">')
    for e in events:
        if e['type']==typ:body.append(f'<a href="{e["image"]}"><img loading="lazy" src="{e["image"]}"></a>')
    body.append('</div>')
(OUT/'index.html').write_text('\n'.join(body),encoding='utf8')
print(json.dumps(dict(output=str(OUT),counts={k:len(v) for k,v in cards.items()},summary=summary,pages=pages),ensure_ascii=False))
