# -*- coding: utf-8 -*-
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou010_control/transfer_689_review'
cap=cv2.VideoCapture(r'E:\DJI\9\DJI_20240310135754_0193_D.MP4')
frames=[];stills=[]
for f in range(598,701):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
    crop=im[880:1110,3200:3800].copy()
    panel=np.full((280,600,3),24,np.uint8);panel[50:]=crop
    cv2.putText(panel,f'frame {f} / {f/25:.2f}s',(10,22),0,.6,(255,255,255),1)
    label='GT157 ends at 604; GT686 starts at 630'
    cv2.putText(panel,label,(10,43),0,.5,(255,255,255),1)
    frames.append(Image.fromarray(cv2.cvtColor(panel,cv2.COLOR_BGR2RGB)))
    if f in [604,610,620,630,650,689]:stills.append(panel)
cap.release()
frames[0].save(P/'GT157_686_continuity.gif',save_all=True,append_images=frames[1:],duration=80,loop=0)
cv2.imwrite(str(P/'GT157_686_continuity.jpg'),np.vstack([np.hstack(stills[i:i+2]) for i in range(0,6,2)]))
print(str(P/'GT157_686_continuity.gif'))
