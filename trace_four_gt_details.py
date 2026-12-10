import json,cv2,numpy as np
from pathlib import Path
from mixed_slice.roi import ROI
root=Path('outputs/segment3_60_90_image_edge');out=root/'four_gt_origins'
p=json.loads((root/'protocol.json').read_text());mask=ROI(p['detector']['roi'],5120,2700).mask
records={r['frame']:r for r in map(json.loads,Path('outputs/segment3_60_90_ablation/C_ios_area.jsonl').open())}
logs=json.loads((root/'F_full_recovery_recovery_events.json').read_text());cap=cv2.VideoCapture(p['video'])
for gid,frames,y0 in [(527,list(range(2170,2196,5)),1530),(448,list(range(2445,2466,4)),1530),(275,list(range(2505,2531,5)),1530),(285,[1799,1900,2100,2300,2509,2588],1080)]:
    panels=[]
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
        crop=img[y0:y0+300,:760].copy();contours,_=cv2.findContours(mask[y0:y0+300,:760].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(crop,contours,-1,(0,255,255),2)
        ds=[]
        for i,d in enumerate(records[f]['detections']):
            x,y,w,h,a=d['xywhr']
            if x<760 and y0<y<y0+300:
                cv2.polylines(crop,[cv2.boxPoints(((x,y-y0),(w,h),np.degrees(a))).astype(np.int32)],True,(255,160,0),1)
                if (gid!=285 and x<220 and y>1680) or (gid==285 and 300<x<500 and y<1250):
                    ds.append(dict(index=i,box=d['xywhr'],conf=d['conf'],events=[e for e in logs if e['frame']==f and e.get('det_index')==i]))
        panel=np.zeros((335,760,3),np.uint8);panel[35:]=crop;cv2.putText(panel,f'GT{gid} origin review | {f} | yellow ROI',(10,23),0,.6,(255,255,255),1);panels.append(panel)
        print(gid,f,json.dumps(ds))
    cv2.imwrite(str(out/f'gt{gid}_entry_roi.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
cap.release()
details={}
for gid,lo,hi in [(527,2170,2188),(448,2445,2464),(275,2503,2518)]:
    rows=[]
    for f in range(lo,hi+1):
        for i,d in enumerate(records[f]['detections']):
            x,y=d['xywhr'][:2]
            if x<150 and 1680<y<1770:
                rows.append(dict(frame=f,x=x,conf=d['conf'],events=[e for e in logs if e['frame']==f and e.get('det_index')==i],tracks=[int(t[5]) for t in records[f]['tracks'] if abs(t[0]-x)<20 and abs(t[1]-y)<15]))
    details[gid]=rows
    print('ENTRY',gid,json.dumps(rows))
(out/'entry_detection_logs.json').write_text(json.dumps(details,indent=2))
