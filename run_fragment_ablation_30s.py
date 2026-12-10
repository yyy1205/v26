"""Frozen 0037 first-30s experiment, source-native crops, six postprocessors, identical trackers."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import ast
import copy
import hashlib
import json
import math
import time
import types
import xml.etree.ElementTree as ET
from collections import defaultdict
import cv2
import numpy as np
import torch
import motmetrics as mm
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from sahi.slicing import get_slice_bboxes
from mixed_slice.roi import ROI
import fragment_ablation as ab

OUT = ROOT / 'outputs/fragment_ablation_0037_30s'
VIDEO = Path(r'E:\DJI\sgybw\video2\DJI_20250302041036_0037_D.MP4')
GT = Path(r'D:\ultralytics-8.1.41\outputs\v8e53-2condence_20260521_150313\mota.xml')
MODEL = ROOT / 'runs/obb/exp_yolo26-3/weights/best.pt'
ROI_PATH = VIDEO.with_name(VIDEO.stem + '_roi.json')


class BoundedPolygon:
    """Exact polygon intersection with a safe AABB rejection, experimental runner only."""
    zero = types.SimpleNamespace(area=0.)
    def __init__(self, polygon):
        self.polygon=polygon;self.area=polygon.area;self.bounds=polygon.bounds
    def intersection(self, other):
        a,b=self.bounds,other.bounds
        if a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1]:return self.zero
        return self.polygon.intersection(other.polygon)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v)), encoding='utf-8')


def source_components():
    """Compile only declarations from the actual entry point, never execute its video/UI loop."""
    source = (ROOT / 'tracktworoi.py').read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    nodes = [n for n in tree.body if
             (isinstance(n, (ast.Assign, ast.FunctionDef)) and 170 <= n.lineno < 444)
             or (isinstance(n, ast.ClassDef) and n.name == 'OBBResultsAdapter')]
    module = types.ModuleType('frozen_tracking_postprocess')
    module.__dict__.update(np=np, cv2=cv2)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'tracktworoi_declarations', 'exec'), module.__dict__)
    original_poly=module._to_poly
    module._to_poly=lambda box:BoundedPolygon(original_poly(box))
    ab.fusion = module
    save(OUT / 'source_identity.json', {'tracktworoi_sha256': hashlib.sha256(source.encode()).hexdigest(),
                                      'fragment_ablation_sha256': hashlib.sha256((ROOT/'fragment_ablation.py').read_bytes()).hexdigest()})
    return module


def poly(box):
    return cv2.boxPoints(((float(box[0]), float(box[1])), (float(box[2]), float(box[3])), float(np.rad2deg(box[4]))))


def ious(a, b):
    result = np.zeros((len(a), len(b)))
    if not len(a) or not len(b): return result
    pa, pb = [poly(x) for x in a], [poly(x) for x in b]
    la, ha = np.array([p.min(0) for p in pa]), np.array([p.max(0) for p in pa])
    lb, hb = np.array([p.min(0) for p in pb]), np.array([p.max(0) for p in pb])
    candidates = np.all(ha[:,None] > lb[None], axis=2) & np.all(hb[None] > la[:,None], axis=2)
    aa, bb = [abs(cv2.contourArea(p)) for p in pa], [abs(cv2.contourArea(p)) for p in pb]
    for i,j in zip(*np.where(candidates)):
        inter = cv2.intersectConvexConvex(pa[i], pb[j])[0]
        result[i,j] = max(0., min(1., inter / max(1e-9, aa[i]+bb[j]-inter)))
    return result


def matching(matrix, threshold=.5):
    if not matrix.size: return [], []
    rows, cols = linear_sum_assignment(-((matrix >= threshold) * 10000 + matrix))
    valid = matrix[rows, cols] >= threshold
    return rows[valid].tolist(), cols[valid].tolist()


def load_gt(n, roi, gt_path=None):
    root = ET.parse(GT if gt_path is None else gt_path).getroot()
    assert int(root.findtext('.//original_size/width')) == roi.mask.shape[1]
    assert int(root.findtext('.//original_size/height')) == roi.mask.shape[0]
    frames = defaultdict(list)
    labels = {'car':0, 'truck':1, 'bus':2}
    for track in root.findall('track'):
        cls = labels[track.attrib['label']]
        for node in track:
            if node.tag not in ('box', 'polygon'): continue
            f = int(node.attrib['frame'])
            if f >= n or node.get('outside') == '1': continue
            if node.tag == 'box':
                x,y,x2,y2 = [float(node.attrib[k]) for k in ('xtl','ytl','xbr','ybr')]
                box = [(x+x2)/2,(y+y2)/2,x2-x,y2-y,np.deg2rad(float(node.get('rotation',0)))]
            else:
                pts=np.array([[float(v) for v in pair.split(',')] for pair in node.get('points').split(';')],np.float32)
                (x,y),(w,h),r=cv2.minAreaRect(pts);box=[x,y,w,h,np.deg2rad(r)]
            if roi.contains({'xywhr':box}): frames[f].append(dict(id=int(track.get('id')), cls=cls, xywhr=box))
    return frames


def boundary(box, windows, width, height):
    p=poly(box); lo=p.min(0); hi=p.max(0)
    for x,y,x2,y2 in windows:
        if hi[1]>y and lo[1]<y2:
            if any(0<edge<width and lo[0]<edge<hi[0] for edge in (x,x2)): return True
        if hi[0]>x and lo[0]<x2:
            if any(0<edge<height and lo[1]<edge<hi[1] for edge in (y,y2)): return True
    return False


def main():
    global OUT, MODEL
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int)
    parser.add_argument('--final1600',action='store_true',help='1600/20%, model input640, batch8, filter-only ROI')
    parser.add_argument('--lightest',action='store_true',help='Use fine-tuned pruned MobileNetV4+SlimNeck')
    args=parser.parse_args()
    if args.final1600:OUT=ROOT/'outputs/fragment_ablation_0037_30s_1600r20_8d'
    if args.lightest:
        if not args.final1600:raise ValueError('--lightest requires --final1600')
        import prune_mobilenetv4_obb  # Register checkpoint compatibility used by model evaluation.
        MODEL=ROOT/'runs/obb/prune_slimneck_200_20/finetune/weights/best.pt'
        OUT=ROOT/'outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned'
    torch.set_num_threads(4);cv2.setNumThreads(4)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    source=source_components()
    cap=cv2.VideoCapture(str(VIDEO));w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5)
    n=min(int(math.ceil(30*fps)),int(cap.get(7)))
    if args.limit:n=min(n,args.limit)
    roi=ROI(dict(path=str(ROI_PATH),mode='blur',feather=51,blur_kernel=101),w,h)
    windows={size:[tuple(b) for b in get_slice_bboxes(h,w,slice_height=size,slice_width=size,overlap_height_ratio=.3,overlap_width_ratio=.3,auto_slice_resolution=False) if roi.mask[b[1]:b[3],b[0]:b[2]].any()] for size in (960,1280)}
    engine=None
    if args.final1600:
        from mixed_slice.engine import Engine
        from mixed_slice.core import grid
        final_cfg=json.loads((ROOT/'scene_slices_config.json').read_text(encoding='utf-8'))
        final_cfg['model']=str(MODEL)
        engine=Engine(final_cfg,OUT/'engine')
        assert (engine.width,engine.height)==(w,h)
        assert Path(final_cfg['video'])==VIDEO and Path(final_cfg['model'])==MODEL
        roi=engine.roi
        final_windows=[win for win in grid(w,h,1600,.2) if roi.mask[win['y']:win['y']+win['valid_h'],win['x']:win['x']+win['valid_w']].any()]
        windows={1600:[(win['x'],win['y'],win['x']+win['valid_w'],win['y']+win['valid_h']) for win in final_windows]}
    gt=load_gt(n,roi)
    cfg=dict(video=str(VIDEO),model=str(MODEL),gt=str(GT),roi=str(ROI_PATH),width=w,height=h,fps=fps,
             frames=n,time_range='[0,30) seconds, original video decoded without re-encoding',
             input_sizes=[960,1280],overlap=.3,batch=4,conf=.3,precision='FP32',
             windows=windows,gt_policy='visible explicit CVAT boxes, center within ROI; no stable-size or fully-entered filtering',
             frame_alignment='video index 0 equals CVAT frame 0; MOT internal counter is separate',
             matching='exact polygon IoU >= 0.5, class-aware one-to-one for detection; class-agnostic MOT',
             metrics_note='Operational threshold metrics, no full-range mAP; duplicate count is unmatched class-correct predictions with IoU>=0.5 to a GT; multi-GT overlap is a diagnostic proxy, not verified false merges',
             postprocess_implementation='Actual tracktworoi declarations with exact AABB rejection before polygon intersection; timings describe this experimental implementation, not unchanged production code',
             variants=list(ab.VARIANTS))
    save(OUT/('protocol_smoke.json' if args.limit else 'protocol.json'),cfg)
    tracker_args=dict(obb_state_model='xywh',track_high_thresh=.7,track_low_thresh=.3,new_track_thresh=.7,
                      track_buffer=120,match_thresh=.6,fuse_score=True,proximity_thresh=.5,
                      appearance_thresh=.5,with_reid=False,model=None,gmc_method='sparseOptFlow')
    cfg['tracker_args']=tracker_args
    if args.final1600:
        cfg.update(input_sizes=[640],slice_sizes=[1600],overlap=.2,batch=8,roi_mode='filter_only',
                   engine_run_token=engine.run_token,detector_config=final_cfg,
                   comparison_note='Final detector pipeline: input640 and filter-only ROI also differ from historical dual-scale run. Compare variants within this run.')
    save(OUT/('protocol_smoke.json' if args.limit else 'protocol.json'),cfg)
    trackers={v:BOTSORT(types.SimpleNamespace(**tracker_args)) for v in ab.VARIANTS}
    acc={v:mm.MOTAccumulator(auto_id=True) for v in ab.VARIANTS}
    totals={v:defaultdict(float) for v in ab.VARIANTS}
    model=engine.model if engine else YOLO(str(MODEL))
    outputs={v:open(OUT/(v+('_smoke' if args.limit else '')+'.jsonl'),'w',encoding='utf-8') for v in ab.VARIANTS}
    timing=[]
    try:
        for frame_id in range(n):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Video ended at {frame_id}')
            cache=OUT/'cache'/f'{frame_id:06d}.json'
            start=time.perf_counter()
            if cache.exists():
                raw=json.loads(cache.read_text()); cached=True
            elif engine is not None:
                raw=engine.raw(frame_id,frame,final_windows,cached=False)
                raw=[d for d in raw if min(d['xywhr'][2:4])>=20 and roi.contains(d)]
                cached=False
                save(cache,raw)
            else:
                masked=roi.apply(frame);raw=[];cached=False
                for size,boxes in windows.items():
                    for offset in range(0,len(boxes),4):
                        batch=boxes[offset:offset+4]
                        results=model.predict([masked[y:y2,x:x2] for x,y,x2,y2 in batch],imgsz=size,conf=.3,device=0,quantize=None,verbose=False)
                        assert len(results)==len(batch)
                        for (x,y,x2,y2),r in zip(batch,results):
                            if r.obb is None:continue
                            for b,c,s in zip(r.obb.xywhr.cpu().numpy(),r.obb.cls.cpu().numpy(),r.obb.conf.cpu().numpy()):
                                b=b.copy();b[:2]+=[x,y]
                                d=dict(xywhr=b,cls=int(c),conf=float(s),slice=[x,y,x2,y2])
                                if min(b[2:4])>=20 and roi.contains(d):raw.append(d)
                save(cache,raw)
            timing.append(dict(frame=frame_id,cached=cached,raw_seconds=time.perf_counter()-start,raw_count=len(raw)))
            targets=gt[frame_id];gboxes=[d['xywhr'] for d in targets]
            edges=np.array([boundary(b,[s for ss in windows.values() for s in ss],w,h) for b in gboxes],bool)
            names=list(ab.VARIANTS);shift=frame_id%len(names);names=names[shift:]+names[:shift]
            for name in names:
                start=time.perf_counter();dets,audit=ab.apply(raw,name,w,h);post=time.perf_counter()-start
                if engine is not None:
                    dets=[d for d in dets if roi.contains(d)]
                mat=ious(gboxes,[d['xywhr'] for d in dets])
                if mat.size: mat*=np.array([d['cls'] for d in targets])[:,None]==np.array([d['cls'] for d in dets])[None,:]
                gi,pi=matching(mat);t=totals[name]
                t['gt']+=len(targets);t['pred']+=len(dets);t['tp']+=len(gi);t['fp']+=len(dets)-len(pi);t['fn']+=len(targets)-len(gi)
                t['boundary_gt']+=sum(edges);t['boundary_tp']+=sum(edges[gi]);t['matched_iou_sum']+=sum(mat[gi,pi])
                unused=np.ones(len(dets),bool);unused[pi]=False
                t['duplicate_fp']+=int(np.sum((mat.max(0)>=.5)&unused)) if len(targets) and len(dets) else 0
                t['multi_gt_overlap_predictions']+=int(np.sum((mat>=.3).sum(0)>=2)) if mat.size else 0
                t['post_seconds']+=post
                for k,val in audit.items():t[k]+=val
                start=time.perf_counter();tracks=trackers[name].update(source.OBBResultsAdapter(dets),img=frame);t['track_seconds']+=time.perf_counter()-start
                tracks=[r for r in tracks if roi.contains({'xywhr':r[:5]})]
                tm=ious(gboxes,[r[:5] for r in tracks]);dist=1-tm;dist[tm<.5]=np.nan
                acc[name].update([g['id'] for g in targets],[int(r[4+1]) for r in tracks],dist)
                outputs[name].write(json.dumps(dict(frame=frame_id,audit=audit,detections=dets,tracks=[r.tolist() for r in tracks]),default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))+'\n')
                if frame_id in (0,450) and name in ('A_nms','F_full'):
                    vis=frame.copy()
                    for d in targets:cv2.polylines(vis,[poly(d['xywhr']).astype(np.int32)],True,(0,255,0),2)
                    for d in dets:cv2.polylines(vis,[poly(d['xywhr']).astype(np.int32)],True,(0,0,255),2)
                    cv2.imwrite(str(OUT/f'overlay_{frame_id:04d}_{name}.jpg'),cv2.resize(vis,(1536,810)))
            if frame_id%10==0:
                save(OUT/'progress.json',dict(done=frame_id+1,total=n,totals=totals))
                print(f'frame {frame_id+1}/{n}, raw={len(raw)}',flush=True)
            if engine is not None and frame_id in (0,1):
                reference=engine.fuse(raw)
                full,_=ab.apply(raw,'F_full',w,h)
                full=[d for d in full if roi.contains(d)]
                def signature(items):
                    return sorted((d['cls'],round(float(d['conf']),6),*[round(float(v),4) for v in d['xywhr']]) for d in items)
                assert signature(reference)==signature(full),'Full variant differs from final detector fusion'
        mh=mm.metrics.create()
        summary={}
        for name,t in totals.items():
            mot=mh.compute(acc[name],metrics=['mota','idf1','precision','recall','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
            summary[name]=dict(t,precision=t['tp']/max(1,t['pred']),recall=t['tp']/max(1,t['gt']),
                               boundary_recall=t['boundary_tp']/max(1,t['boundary_gt']),mean_matched_iou=t['matched_iou_sum']/max(1,t['tp']),
                               duplicates_per_frame=t['duplicate_fp']/n,post_ms_per_frame=t['post_seconds']*1000/n,mot=mot)
        save(OUT/('summary_smoke.json' if args.limit else 'summary.json'),dict(frames=n,results=summary,raw_timing=timing))
        save(OUT/'progress.json',dict(done=n,total=n,completed=True))
        print('COMPLETED',flush=True)
    finally:
        cap.release()
        if engine is not None:engine.cap.release()
        for handle in outputs.values():handle.close()


if __name__=='__main__':main()
