# -*- coding: utf-8 -*-
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import cv2,numpy as np
from PIL import Image
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI
P=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou010_control'
OUT=P/'transfer_689_review';cfg=json.loads((P/'protocol.json').read_text(encoding='utf8'))
w,h=cfg['video_size'];gt=load_gt(1125,ROI(cfg['detector']['roi'],w,h),cfg['gt'])
cap=cv2.VideoCapture(cfg['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,550)
# Same spatial crop in every frame; full route remains visible.
x0,y0,cw,ch=2850,900,950,250
vw,vh=1900,1150
video=OUT/'GT157_686_continuous_slow.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),8,(vw,vh));assert writer.isOpened()
gif=[];stills=[]
for f in range(550,726):
    ok,image=cap.read();assert ok
    raw=image[y0:y0+ch,x0:x0+cw].copy();marked=raw.copy()
    target=[g for g in gt[f] if g['id'] in [157,686]]
    for g in target:
        color=(0,220,255) if g['id']==157 else (255,220,0)
        pts=poly(g['xywhr'])-[x0,y0];cv2.polylines(marked,[pts.astype(np.int32)],True,color,2,cv2.LINE_AA)
        center=pts.mean(0).astype(int)
        cv2.arrowedLine(marked,(int(center[0]),20),tuple(center),color,2,cv2.LINE_AA,tipLength=.12)
    panel=np.full((vh,vw,3),24,np.uint8)
    # Two stacked enlarged views make vehicle details easier to compare.
    panel[130:630]=cv2.resize(raw,(vw,ch*2));panel[640:1140]=cv2.resize(marked,(vw,ch*2))
    status=' + '.join('GT'+str(g['id']) for g in target) or 'NO ACTIVE GT157 / GT686 annotation'
    texts=[f'Frame {f} | video time {f/25:.2f}s | playback 8 fps (original 25 fps)',
           'TOP: untouched video crop. BOTTOM: same image + actual GT box only.',
           f'Annotation now: {status}',
           'GT157 ends: 604 | GT686 visible: 630-633, then 689 onward | No model ID drawn']
    for k,t in enumerate(texts):cv2.putText(panel,t,(15,26+k*29),0,.75,(245,245,245),1,cv2.LINE_AA)
    writer.write(panel)
    if 595<=f<=705 and f%2==0:gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(panel,(1140,690)),cv2.COLOR_BGR2RGB)))
    if f in [598,604,610,620,630,640,660,680,689,700]:
        cv2.imwrite(str(OUT/f'zoom_frame_{f:06d}.jpg'),panel);stills.append(panel)
writer.release();cap.release()
gif[0].save(OUT/'GT157_686_continuous_slow.gif',save_all=True,append_images=gif[1:],duration=240,loop=0)
(OUT/'continuous_review.html').write_text('<meta charset="utf-8"><style>body{background:#181818;color:white;font-family:Arial}video,img{max-width:100%}</style><h1>GT157 与 GT686：连续慢放复核</h1><p>上方是无框原画面，下方仅显示当帧实际GT框。GT157黄色，GT686青色。画面范围固定；没有补画缺失GT，也没有模型轨迹框。原视频第550–725帧，以8fps慢放。</p><video controls loop src="GT157_686_continuous_slow.mp4"></video><p>若视频无法播放，可查看下方动图。</p><img src="GT157_686_continuous_slow.gif">',encoding='utf8')
print(video)
