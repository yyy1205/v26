# -*- coding: utf-8 -*-
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import cv2,numpy as np
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI
P=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou010_control'
OUT=P/'transfer_689_review';OUT.mkdir(exist_ok=True)
p=json.loads((P/'protocol.json').read_text(encoding='utf8'));w,h=p['video_size']
gt=load_gt(1125,ROI(p['detector']['roi'],w,h),p['gt'])
records={r['frame']:r for r in map(json.loads,(P/'F_full_recovery.jsonl').open())}
frames=[603,604,630,688,689,699];tid=1112
centers=[g['xywhr'][:2] for f in frames for g in gt[f] if g['id'] in [157,686]]
center=np.mean(centers,axis=0);side=600;lo=np.maximum(0,np.minimum([w-side,h-side],(center-side/2).astype(int)))
cap=cv2.VideoCapture(p['video']);cards=[]
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read();assert ok
    raw=image[lo[1]:lo[1]+side,lo[0]:lo[0]+side];left=raw.copy();right=raw.copy()
    targets=[g for g in gt[f] if g['id'] in [157,686]];tracks=[t for t in records[f]['tracks'] if int(t[5])==tid]
    dets=records[f]['detections'];near=[d for d in dets if any(np.linalg.norm(np.array(d['xywhr'][:2])-g['xywhr'][:2])<60 for g in targets)]
    for g in targets:cv2.polylines(left,[np.int32(poly(g['xywhr'])-lo)],True,(50,240,50),3)
    for d in near:cv2.polylines(right,[np.int32(poly(d['xywhr'])-lo)],True,(255,210,30),1)
    for t in tracks:cv2.polylines(right,[np.int32(poly(t[:5])-lo)],True,(0,60,255),3)
    card=np.full((740,1200,3),24,np.uint8);card[130:730,:600]=left;card[130:730,600:]=right
    labels=[f'Frame {f} | {f/25:.2f} s | '+('RECOVERY / TRANSFER' if f==689 else ''),
            'LEFT: GT '+(', '.join(str(g['id']) for g in targets) or '157/686 absent')+' (green)',
            f'RIGHT: track ID {tid} '+('PRESENT (red)' if tracks else 'ABSENT')+'; detections (cyan)',
            'GT157 -> GT686 | Recovery: similarity 0.7398, ProbIoU 0.2478, one candidate']
    for k,t in enumerate(labels):cv2.putText(card,t,(12,27+k*29),0,.65,(240,240,240),1,cv2.LINE_AA)
    filename=f'frame_{f:06d}.jpg';cv2.imwrite(str(OUT/filename),card);cards.append(card)
cap.release()
sheet=np.vstack([np.hstack(cards[i:i+2]) for i in range(0,len(cards),2)])
cv2.imwrite(str(OUT/'TRANSFER_689_overview.jpg'),sheet)
(OUT/'index.html').write_text('<meta charset="utf-8"><title>640 15% IoU0.1 TRANSFER</title><style>body{background:#181818;color:white;font-family:Arial}img{max-width:100%}</style><h1>640＋15%，恢复IoU=0.1：GT157→GT686</h1><p>左侧仅绘制GT，右侧绘制检测框（青色）及ID1112轨迹框（红色）。固定同一裁剪区域。GT编号变化不等于已确认车辆变化。</p>'+''.join(f'<img src="frame_{f:06d}.jpg">' for f in frames),encoding='utf8')
print(str(OUT/'TRANSFER_689_overview.jpg'))
