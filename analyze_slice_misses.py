"""Inspect reference-relative unmatched boxes; no inference or tracker changes."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from mixed_slice.core import read, save, grid, rotated_iou

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/mixed_slices_112_v1')
OUT=ROOT/'miss_analysis'


def run():
    OUT.mkdir(exist_ok=True)
    manifest=read(ROOT/'manifest.json');W,H=manifest['video_size'];fps=manifest['fps']
    frames=read(ROOT/'samples.json')['validation']
    schemes={'fixed_960':[960],'fixed_1280':[1280],'joint_960_1280':[960,1280]}
    references={f:read(ROOT/'reference_640'/f'{f:08d}.json')['detections'] for f in frames}
    allref=[d for ds in references.values() for d in ds]
    stats={}
    for cls in sorted({d['cls'] for d in allref}):
        boxes=[d for d in allref if d['cls']==cls]
        lengths=np.array([[max(d['xywhr'][2:4]),min(d['xywhr'][2:4]),np.prod(d['xywhr'][2:4])] for d in boxes])
        stats[str(cls)]={'count':len(boxes),'long_short_area_median':np.median(lengths,axis=0).tolist(),
                         'q1':np.percentile(lengths,25,axis=0).tolist(),'q3':np.percentile(lengths,75,axis=0).tolist()}
    cap=cv2.VideoCapture(manifest['config']['video']);rows=[];tiles={s:[] for s in schemes};maps={}
    roi=None
    if manifest['config'].get('roi'):
        from mixed_slice.roi import ROI
        roi=ROI(manifest['config']['roi'],W,H)
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read()
        if not ok:raise RuntimeError(f)
        # Large connected black regions approximate the already masked ROI exterior.
        black=(img.max(axis=2)<=8).astype(np.uint8)
        n,labels,components,_=cv2.connectedComponentsWithStats(black,8)
        keep=np.flatnonzero(components[:,cv2.CC_STAT_AREA]>=10000);keep=keep[keep!=0]
        exterior=np.isin(labels,keep).astype(np.uint8)
        if roi is not None:exterior=(roi.mask==0).astype(np.uint8)
        distance=cv2.distanceTransform(1-exterior,cv2.DIST_L2,5)
        if not maps:maps={s:img.copy() for s in schemes}
        for scheme,sizes in schemes.items():
            trial=read(ROOT/'validation_trials'/f'{f:08d}_{scheme}.json')
            pred=trial['detections'];windows=[w for size in sizes for w in grid(W,H,size,.25)]
            for problem in trial['report']['problems']:
                if problem['kind']!='unmatched_reference':continue
                d=references[f][problem['reference_index']];x,y,w,h,r=d['xywhr'];p=np.array(d['points'])
                lo=p.min(0);hi=p.max(0);outer=float(min(lo[0],lo[1],W-hi[0],H-hi[1]))
                containing=[t for t in windows if t['x']<=x<t['x']+t['valid_w'] and t['y']<=y<t['y']+t['valid_h']]
                margins=[min(lo[0]-t['x'],lo[1]-t['y'],t['x']+t['valid_w']-hi[0],t['y']+t['valid_h']-hi[1]) for t in containing]
                same=[(i,rotated_iou(d,b)) for i,b in enumerate(pred) if b['cls']==d['cls']]
                best=max(same,key=lambda a:a[1]) if same else (None,0.)
                nearest=min(range(len(pred)),key=lambda j:np.linalg.norm(np.array(pred[j]['xywhr'][:2])-[x,y])) if pred else None
                st=stats[str(d['cls'])];values=np.array([max(w,h),min(w,h),w*h]);q1=np.array(st['q1']);q3=np.array(st['q3'])
                outlier=((values<q1-1.5*(q3-q1))|(values>q3+1.5*(q3-q1))).tolist()
                tile_id=len(tiles[scheme])+1
                row={'scheme':scheme,'id':tile_id,'frame':f,'time_s':f/fps,'reference_index':problem['reference_index'],
                     'cls':d['cls'],'confidence':d['conf'],'xywhr':d['xywhr'],'image_edge_box_gap_px':outer,
                     'roi_black_boundary_center_distance_px':float(distance[min(H-1,round(y)),min(W-1,round(x))]),
                     'best_window_box_margin_px':float(max(margins)),
                     'long_short_area_ratio_to_class_median':(values/np.array(st['long_short_area_median'])).tolist(),
                     'long_short_area_iqr_outlier':outlier,'best_same_class_iou':best[1],
                     'nearest_prediction':pred[nearest] if nearest is not None else None,
                     'nearest_center_distance_px':float(np.linalg.norm(np.array(pred[nearest]['xywhr'][:2])-[x,y])) if nearest is not None else None,
                     'nearest_iou':rotated_iou(d,pred[nearest]) if nearest is not None else None}
                rows.append(row)
                cx=int(np.clip(x-180,0,W-360));cy=int(np.clip(y-110,0,H-220));tile=img[cy:cy+220,cx:cx+360].copy()
                if nearest is not None:cv2.polylines(tile,[(np.array(pred[nearest]['points'])-[cx,cy]).astype(np.int32)],True,(255,255,0),2)
                cv2.polylines(tile,[(p-[cx,cy]).astype(np.int32)],True,(0,0,255),2)
                canvas=np.zeros((280,360,3),np.uint8);canvas[:220]=tile
                texts=[f"#{tile_id} f={f} t={f/fps:.1f}s cls={d['cls']}",f"L/S={max(w,h):.0f}/{min(w,h):.0f} edge={outer:.0f} IoU={best[1]:.2f}"]
                for k,t in enumerate(texts):cv2.putText(canvas,t,(6,242+23*k),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                tiles[scheme].append(canvas)
                cv2.circle(maps[scheme],(round(x),round(y)),12,(0,0,255),2)
                cv2.putText(maps[scheme],str(tile_id),(round(x)+12,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
    cap.release()
    summary={}
    for s in schemes:
        rs=[r for r in rows if r['scheme']==s]
        summary[s]={'misses':len(rs),'box_within_32px_image_edge':sum(r['image_edge_box_gap_px']<=32 for r in rs),
                    'box_within_80px_image_edge':sum(r['image_edge_box_gap_px']<=80 for r in rs),
                    'no_window_with_32px_box_context':sum(r['best_window_box_margin_px']<32 for r in rs),
                    'roi_boundary_center_within_32px':sum(r['roi_black_boundary_center_distance_px']<=32 for r in rs),
                    'long_short_area_iqr_outlier_counts':np.sum([r['long_short_area_iqr_outlier'] for r in rs],axis=0).tolist() if rs else [0,0,0],
                    'nearest_center_within_10px':sum(r['nearest_center_distance_px'] is not None and r['nearest_center_distance_px']<=10 for r in rs),
                    'median_long_short_area_ratio':np.median([r['long_short_area_ratio_to_class_median'] for r in rs],axis=0).tolist() if rs else None}
        cv2.imwrite(str(OUT/f'{s}_locations.png'),maps[s])
        if tiles[s]:
            blank=np.zeros_like(tiles[s][0]);items=tiles[s]+[blank]*((-len(tiles[s]))%4)
            montage=np.vstack([np.hstack(items[i:i+4]) for i in range(0,len(items),4)])
            cv2.imwrite(str(OUT/f'{s}_crops.jpg'),montage)
    save(OUT/'analysis.json',{'note':'Reference-relative unmatched boxes. IQR is descriptive, not a vehicle validity judgment. ROI boundary uses configured polygons if available, otherwise large black components. All coordinates original pixels.',
                            'class_size_stats':stats,'summary':summary,'misses':rows})
    print(json.dumps({'class_size_stats':stats,'summary':summary},indent=2))

if __name__=='__main__':run()
