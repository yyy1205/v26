"""Geometry, sampling and reference-relative evaluation (no model side effects)."""
import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

VERSION = 'mixed-slices-v1.0'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def file_id(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def window(x, y, size, width, height):
    x = int(np.clip(x, 0, max(0, width - size)))
    y = int(np.clip(y, 0, max(0, height - size)))
    return {'x': x, 'y': y, 'size': size, 'valid_w': min(size, width-x),
            'valid_h': min(size, height-y), 'id': f'{size}_{x}_{y}'}


def grid(width, height, size, overlap=.25):
    def axis(length):
        end = max(0, length-size)
        step = max(1, round(size*(1-overlap)))
        return sorted(set([*range(0, end+1, step), end]))
    return [window(x,y,size,width,height) for y in axis(height) for x in axis(width)]


def covered(windows, width, height):
    """Exact rectangle-union coverage by x sweep, including small-image validity."""
    xs = sorted({0,width,*[w['x'] for w in windows],*[w['x']+w['valid_w'] for w in windows]})
    for left,right in zip(xs,xs[1:]):
        if right<=left: continue
        intervals=sorted((w['y'],w['y']+w['valid_h']) for w in windows
                         if w['x']<=left and w['x']+w['valid_w']>=right)
        end=0
        for lo,hi in intervals:
            if lo>end: return False
            end=max(end,hi)
        if end<height: return False
    return bool(windows)


def crop(frame, w):
    image=np.full((w['size'],w['size'],3),114,dtype=np.uint8)
    image[:w['valid_h'],:w['valid_w']]=frame[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']]
    return image


def points(xywhr):
    x,y,w,h,r=map(float,xywhr)
    return cv2.boxPoints(((x,y),(w,h),np.degrees(r))).tolist()


def detection(xywhr, cls, conf, sources, slice_box=None):
    a=list(map(float,xywhr))
    out={'xywhr':a,'points':points(a),'cls':int(cls),'conf':float(conf),'sources':list(sources)}
    if slice_box is not None: out['slice']=list(slice_box)
    return out


def map_detection(local, cls, conf, w):
    """Ultralytics has already undone letterbox; only translate original crop pixels."""
    a=np.asarray(local,dtype=float).copy()
    if not np.isfinite(a).all() or min(a[2:4])<=0: return None
    if not (0<=a[0]<w['valid_w'] and 0<=a[1]<w['valid_h']): return None
    a[:2]+=[w['x'],w['y']]
    return detection(a,cls,conf,[w['id']], [w['x'],w['y'],w['x']+w['valid_w'],w['y']+w['valid_h']])


def sample_frames(count, cfg):
    """Dispersed validation blocks; random stratification strictly inside each split."""
    blocks=cfg['blocks']; ncal=cfg['calibration_frames']; nval=cfg['validation_frames']
    if count<blocks or blocks<3: raise ValueError('Too few video frames/time blocks')
    edges=np.linspace(0,count,blocks+1,dtype=int)
    nv=max(1,min(blocks-1,round(blocks*cfg['validation_block_fraction'])))
    valblocks=set(np.linspace(0,blocks-1,nv,dtype=int).tolist())
    rng=np.random.default_rng(cfg['seed'])
    result={'blocks':[{'id':i,'start':int(edges[i]),'end_exclusive':int(edges[i+1]),
                      'split':'validation' if i in valblocks else 'calibration'} for i in range(blocks)]}
    for split,n in [('calibration',ncal),('validation',nval)]:
        ranges=[b for b in result['blocks'] if b['split']==split]
        allocations=[n//len(ranges)+(i<n%len(ranges)) for i in range(len(ranges))]
        selected=[]
        for b,k in zip(ranges,allocations):
            if k>b['end_exclusive']-b['start']: raise ValueError('Sampling exceeds block capacity')
            strata=np.linspace(b['start'],b['end_exclusive'],k+1,dtype=int)
            selected.extend(int(rng.integers(lo,hi)) for lo,hi in zip(strata,strata[1:]))
        result[split]=sorted(selected)
    assert not set(result['calibration'])&set(result['validation'])
    return result


def rotated_iou(a,b):
    p=np.asarray(a['points'],np.float32);q=np.asarray(b['points'],np.float32)
    if np.any(p.max(0)<q.min(0)) or np.any(q.max(0)<p.min(0)): return 0.
    inter,_=cv2.intersectConvexConvex(cv2.convexHull(p),cv2.convexHull(q))
    union=cv2.contourArea(p)+cv2.contourArea(q)-inter
    return float(np.clip(inter/union,0,1)) if union>0 else 0.


def assignment(ious, valid):
    """Lexicographic: maximum valid cardinality, then maximum sum IoU."""
    n,m=ious.shape
    if not n or not m: return []
    bonus=min(n,m)+1
    utility=np.where(valid,bonus+ious,0.)
    ri,ci=linear_sum_assignment(-utility)
    return [(int(i),int(j)) for i,j in zip(ri,ci) if valid[i,j]]


def compare(reference,predicted,cfg):
    ious=np.zeros((len(reference),len(predicted)))
    for i,a in enumerate(reference):
        for j,b in enumerate(predicted):
            ious[i,j]=rotated_iou(a,b)
    valid=ious>=cfg['match_iou']
    # Also explicitly require class equality even if a user chooses a zero threshold.
    for i,a in enumerate(reference):
        for j,b in enumerate(predicted): valid[i,j] &= a['cls']==b['cls']
    pairs=assignment(ious,valid)
    matches=[];problems=[]
    for i,j in pairs:
        error=float(np.linalg.norm(np.array(reference[i]['xywhr'][:2])-predicted[j]['xywhr'][:2]))
        good=(cfg['center_error_px'] is None or error<=cfg['center_error_px']) and ious[i,j]>=cfg['quality_iou']
        matches.append({'reference_index':i,'prediction_index':j,'iou':float(ious[i,j]),'center_error_px':error,'qualified':bool(good)})
        if not good: problems.append({'kind':'localization','reference_index':i,'xywhr':reference[i]['xywhr'],'center_error_px':error,'iou':float(ious[i,j])})
    used={i for i,j in pairs};usedpred={j for i,j in pairs}
    for i,a in enumerate(reference):
        if i not in used: problems.append({'kind':'unmatched_reference','reference_index':i,'xywhr':a['xywhr']})
    geometry_pairs=assignment(ious,ious>=cfg['match_iou'])
    class_changes=[{'reference_index':i,'prediction_index':j,'reference_class':reference[i]['cls'],
                   'prediction_class':predicted[j]['cls'],'iou':float(ious[i,j])}
                  for i,j in geometry_pairs if reference[i]['cls']!=predicted[j]['cls']]
    return {'reference_count':len(reference),'prediction_count':len(predicted),'matched':len(pairs),
            'class_agnostic_matched':len(geometry_pairs),'class_change_matches':class_changes,
            'qualified':sum(m['qualified'] for m in matches),'matches':matches,'problems':problems,
            'additional_detections':[p for j,p in enumerate(predicted) if j not in usedpred]}


def aggregate(frames,cfg):
    n=sum(f['reference_count'] for f in frames);matched=sum(f['matched'] for f in frames)
    qualified=sum(f['qualified'] for f in frames)
    matches=[m for f in frames for m in f['matches']]
    errors=[m['center_error_px'] for m in matches];ious=[m['iou'] for m in matches]
    ratio=lambda k,total:k/total if total else 1.
    perframe=[ratio(f['qualified'],f['reference_count']) for f in frames]
    ret={'reference_count':n,'matched':matched,'qualified':qualified,'retention':ratio(matched,n),
         'qualified_retention':ratio(qualified,n),'worst_frame_qualified_retention':min(perframe,default=1.),
         'center_median_px':float(np.median(errors)) if errors else None,
         'center_p95_px':float(np.percentile(errors,95)) if errors else None,
         'mean_rotated_iou':float(np.mean(ious)) if ious else None,
         'additional_count':sum(len(f['additional_detections']) for f in frames)}
    ret['class_agnostic_unmatched']=sum(f['reference_count']-f.get('class_agnostic_matched',f['matched']) for f in frames)
    ret['class_change_count']=sum(len(f.get('class_change_matches',[])) for f in frames)
    ret['passes']=ret['retention']>=cfg['retention'] and ret['qualified_retention']>=cfg['qualified_retention'] and ret['worst_frame_qualified_retention']>=cfg['per_frame_qualified_retention']
    return ret


def candidates(problems,size,width,height,cfg,reference_grid):
    positions=[p['xywhr'] for p in problems]
    if size==640:
        pool=reference_grid
    else:
        snap=cfg['snap_px'];pool=[]
        centers={tuple(round(v/snap)*snap for v in p[:2]) for p in positions}
        for x,y in sorted(centers):
            pool.append(window(x-size/2,y-size/2,size,width,height))
        # Neighbor-cluster means allow one supplemental window to cover several errors.
        for x,y in sorted(centers):
            neighbors=[p for p in centers if abs(p[0]-x)<size/2 and abs(p[1]-y)<size/2]
            cx,cy=np.mean(neighbors,axis=0)
            pool.append(window(round(cx/snap)*snap-size/2,round(cy/snap)*snap-size/2,size,width,height))
    unique={w['id']:w for w in pool}
    def score(w):
        pad=cfg['context_px']
        return sum(w['x']+pad<=p[0]-max(p[2:4])/2 and p[0]+max(p[2:4])/2<=w['x']+w['size']-pad
                   and w['y']+pad<=p[1]-max(p[2:4])/2 and p[1]+max(p[2:4])/2<=w['y']+w['size']-pad for p in positions)
    return sorted(unique.values(),key=lambda w:(-score(w),w['id']))[:cfg['max_candidates']]
