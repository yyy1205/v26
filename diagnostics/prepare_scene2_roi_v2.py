"""Prepare a reviewable ROI draft from user strokes without activating it."""
import json
from pathlib import Path
import cv2,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

old=Path('outputs/scene2_0193_five_segments_entry80/inputs/DJI_20240310135754_0193_D_roi.json')
data=json.loads(old.read_text())
pts=data['roi_polys_modes'][0]['pts']
start=pts.index([2082,840]);end=pts.index([2973,429])
red=[[2134,840],[2134,938],[2306,932],[2419,917],[2522,889],[2616,851],[2691,806],
     [2756,747],[2809,682],[2844,615],[2884,529],[2934,463],[2973,429]]
newpts=pts[:start+1]+red+pts[end+1:]
polygon=Polygon(newpts);assert polygon.is_valid and polygon.area>0
data['roi_polys_modes'][0]['pts']=newpts
data['annotation_note']='Draft interpretation: replace blue old upper ramp boundary with red boundary; native coordinates digitized from user image at 1.875x. Awaiting clarification before experiment activation.'
target=Path('configs/scene2_0193_roi_user_v2_draft.json');target.write_text(json.dumps(data,indent=2))
exitdata=json.loads(Path('configs/scene2_0193_exit_annotations.json').read_text())
green=[r for r in exitdata['exits'] if r['id'] in ['X2','X3','X4']]
portals=dict(video=exitdata['video'],image_size=[3840,2160],coordinate_system='native_image_pixels',
    kind='designated_entry_exit_regions',exit_only=False,entry_band_px=80,exit_band_px=60,
    entries=green,exits=green,source='User green marks: both entry and exit; upper-right former X1 removed.')
Path('configs/scene2_0193_portals_user_v2_draft.json').write_text(json.dumps(portals,indent=2))
cap=cv2.VideoCapture(exitdata['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,2999);ok,bgr=cap.read();cap.release();assert ok
image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(20,7),layout='constrained')
for ax,points,title in zip(axs,[pts,newpts],['原 ROI','修改草案：红线替换蓝色边界，绿色为入口及出口']):
    mask=np.zeros((2160,3840),np.uint8);cv2.fillPoly(mask,[np.array(points,np.int32)],255)
    ax.imshow(image);shade=np.zeros((2160,3840,4));shade[mask==0]=[0,0,0,.45];ax.imshow(shade)
    q=np.array(points+[points[0]]);ax.plot(q[:,0],q[:,1],color='#ffff00',lw=1.5)
    if points is newpts:
        q=np.array(red);ax.plot(q[:,0],q[:,1],color='#ff3333',lw=3)
        for r in green:
            q=np.array(r['points']);ax.plot(q[:,0],q[:,1],color='#00ff77',lw=5)
            ax.text(*q[len(q)//2],r['id']+' 进/出',color='white',fontsize=11,bbox=dict(facecolor='black',alpha=.7,pad=2))
    ax.set_title(title,fontsize=15);ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('ROI 修改预览：阴影为不参与检测、跟踪及评价的区域',fontsize=17)
out=Path('outputs/scene2_0193_roi_v2_preview');out.mkdir(exist_ok=True)
fig.savefig(out/'roi_before_after.png',dpi=150);plt.close(fig)
print('Draft ROI and preview saved; not activated.')
