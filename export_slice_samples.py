"""Save actual sampled frames and reference/validation overlays without inference."""
import sys
from pathlib import Path
import cv2
import numpy as np
from mixed_slice.core import read
from mixed_slice.roi import ROI

root=Path(sys.argv[1]);m=read(root/'manifest.json');samples=read(root/'samples.json')
w,h=m['video_size'];roi=ROI(m['config']['roi'],w,h) if m['config'].get('roi') else None
cap=cv2.VideoCapture(m['config']['video'])
for split in ['calibration','validation']:
    out=root/'sample_images'/split;out.mkdir(parents=True,exist_ok=True)
    for index in samples[split]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
        if not ok:raise RuntimeError(index)
        cv2.imwrite(str(out/f'{index:08d}_original.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,95])
        if split!='validation':continue
        panels=[]
        for name in ['fixed_640','fixed_960','fixed_1280','joint_960_1280','mixed']:
            d=read(root/'validation_trials'/f'{index:08d}_{name}.json');img=roi.preview(frame) if roi else frame.copy()
            for box in d['detections']:cv2.polylines(img,[np.array(box['points'],np.int32)],True,(0,255,0),2)
            reference=read(root/'reference_640'/f'{index:08d}.json')['detections']
            for p in d['report']['problems']:
                if p['kind']=='unmatched_reference':cv2.polylines(img,[np.array(reference[p['reference_index']]['points'],np.int32)],True,(0,0,255),4)
            img=cv2.resize(img,(1280,round(h*1280/w)))
            cv2.putText(img,f"{name} frame={index} unmatched={d['report']['reference_count']-d['report']['matched']}",(15,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            panels.append(img)
        panels.append(np.zeros_like(panels[0]))
        montage=np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])])
        cv2.imwrite(str(out/f'{index:08d}_comparison.jpg'),montage,[cv2.IMWRITE_JPEG_QUALITY,95])
cap.release()
print('Exported sampled frames and validation comparisons:',root/'sample_images')
