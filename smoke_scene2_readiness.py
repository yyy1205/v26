"""Five sampled-frame detector/ROI/GT compatibility checks, not a tracking experiment."""
import json,time
from pathlib import Path
import cv2,numpy as np,torch
import prune_mobilenetv4_obb
from mixed_slice.engine import Engine
from mixed_slice.core import grid
import fragment_ablation as ab
from run_fragment_ablation_30s import load_gt,ious,matching,save,poly
from ultralytics.trackers.identity_recovery import VRAIEncoder,vehicle_crop

out=Path('outputs/scene2_0193_readiness');cfg=json.loads((out/'scene2_config.json').read_text())
torch.set_num_threads(4);cv2.setNumThreads(4)
engine=Engine(cfg,out/'smoke_engine');gt=load_gt(3000,engine.roi,Path(r'E:\DJI\9\mota02.xml'))
windows=[x for x in grid(engine.width,engine.height,1600,.2) if engine.roi.mask[x['y']:x['y']+x['valid_h'],x['x']:x['x']+x['valid_w']].any()]
rows=[];image0=None;crop0=None
for f in [0,750,1500,2250,2999]:
    im=engine.frame(f);begun=time.time();raw=engine.raw(f,im,windows,cached=False)
    raw=[d for d in raw if min(d['xywhr'][2:4])>=20 and engine.roi.contains(d)]
    ds,audit=ab.apply(raw,'C_ios_area',engine.width,engine.height);ds=[d for d in ds if engine.roi.contains(d)]
    g=gt[f];sim=ious([x['xywhr'] for x in g],[d['xywhr'] for d in ds]);sim*=np.array([x['cls'] for x in g])[:,None]==np.array([d['cls'] for d in ds])[None,:]
    gi,pi=matching(sim)
    row=dict(frame=f,seconds=f/engine.fps,gt=len(g),detections=len(ds),tp=len(gi),fp=len(ds)-len(pi),fn=len(g)-len(gi),elapsed=time.time()-begun,audit=audit)
    rows.append(row);print(json.dumps(row),flush=True)
    if f==0:
        image0=im;crop0=vehicle_crop(im,g[0]['xywhr'])
        draw=engine.roi.preview(im)
        for d in ds:cv2.polylines(draw,[np.int32(poly(d['xywhr']))],True,(0,0,255),2)
        for b in g:cv2.polylines(draw,[np.int32(poly(b['xywhr']))],True,(0,255,0),1)
        cv2.imwrite(str(out/'smoke_detection_frame0.jpg'),draw)
policy=json.loads(Path('outputs/four_segments_newroi_entry80_gt7/segment1_0_30/protocol.json').read_text())
encoder=VRAIEncoder(policy['reid']);feat=encoder([crop0]);assert np.isfinite(feat).all()
save(out/'smoke_results.json',dict(frames=rows,reid_shape=list(feat.shape),reid_norm=float(np.linalg.norm(feat[0])),note='Sparse compatibility samples, not full tracking metrics. Original supplied ROI; no changes.'))
engine.cap.release();print('COMPLETED',flush=True)
