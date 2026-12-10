"""Read-only overlap audit of saved fused reference_640."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from mixed_slice.core import read,save
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/mixed_slices_0037_roi_recall');out=[]
def overlap(a,b):
    p=np.array(a['points'],np.float32);q=np.array(b['points'],np.float32)
    area1=cv2.contourArea(p);area2=cv2.contourArea(q)
    inter,_=cv2.intersectConvexConvex(p,q)
    return float(inter/min(area1,area2)),float(inter/(area1+area2-inter))
for f in read(root/'samples.json')['validation']:
    ds=read(root/'reference_640'/f'{f:08d}.json')['detections']
    misses={p['reference_index'] for p in read(root/'validation_trials'/f'{f:08d}_mixed.json')['report']['problems'] if p['kind']=='unmatched_reference'}
    for i,a in enumerate(ds):
        for j in range(i+1,len(ds)):
            b=ds[j];ios,iou=overlap(a,b)
            if ios>.5:
                out.append({'frame':f,'indices':[i,j],'ios':ios,'iou':iou,'classes':[a['cls'],b['cls']],
                            'sizes':[a['xywhr'][2:4],b['xywhr'][2:4]],'is_unmatched':[i in misses,j in misses]})
    for i in misses:
        neighbors=[(overlap(ds[i],b)[0],j,overlap(ds[i],b)[1]) for j,b in enumerate(ds) if i!=j]
        ios,j,iou=max(neighbors)
        print(json.dumps({'frame':f,'ref_index':i,'size':ds[i]['xywhr'][2:4],'sources':ds[i]['sources'],
                          'best_other_reference':j,'ios':ios,'iou':iou,'other_size':ds[j]['xywhr'][2:4]},ensure_ascii=False))
save(root/'visual_review'/'reference_overlap_audit.json',{'ios_over_0_5_pairs':out})
print('PAIRS_OVER_0.5',len(out));print(json.dumps(out,ensure_ascii=False))
