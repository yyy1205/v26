"""Window plans, temporally isolated sampling and reference-relative metrics."""
import math
import numpy as np
from mixed_slice.core import grid, digest, sample_frames, compare


def windows(width,height,length,overlap,roi=None):
    if not isinstance(length,int) or not isinstance(overlap,int) or length<=0 or not 0<=overlap<length:
        raise ValueError('L and O must be integers with 0 <= O < L')
    result=grid(width,height,length,overlap/length)
    if roi is not None:
        result=[w for w in result if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    return result


def covered_scope(plan,width,height,roi=None):
    mask=np.zeros((height,width),np.uint8)
    for w in plan:mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']]=1
    scope=roi.mask>0 if roi is not None else np.ones_like(mask,dtype=bool)
    return bool(np.all(mask[scope]))


def infer_overlaps(detections,cfg):
    """Use calibration OBB axis projections; rare classes get equal protection."""
    grouped={};records=[]
    for d in detections:
        pts=np.asarray(d['points'],dtype=float)
        dx,dy=np.ptp(pts,axis=0)
        if not np.isfinite([dx,dy]).all() or min(dx,dy)<=0:continue
        extent=float(max(dx,dy));grouped.setdefault(str(d['cls']),[]).append(extent)
        records.append([float(dx),float(dy)])
    if not records:
        return {'overlap_pixels':[],'status':'no_reference_targets_use_reference','instances':0}
    quantiles=cfg['quantiles'];context=cfg['context_ratio'];alignment=cfg['alignment_px']
    candidates=[];derivation=[]
    for q in quantiles:
        by_class={k:float(np.quantile(v,q)) for k,v in grouped.items()}
        extent=max(by_class.values())
        value=max(1,int(math.ceil(extent*(1+2*context)/alignment)*alignment))
        candidates.append(value)
        derivation.append({'quantile':q,'class_projection_quantiles':by_class,'overlap_px':value})
    return {'overlap_pixels':sorted(set(candidates)),'status':'calibration_reference_only',
            'instances':len(records),'class_counts':{k:len(v) for k,v in grouped.items()},
            'max_projection_x':max(r[0] for r in records),'max_projection_y':max(r[1] for r in records),
            'context_ratio_per_side':context,'alignment_px':alignment,'derivation':derivation,
            'meaning':'Overlap from max(horizontal, vertical) OBB span. Quantiles are search proposals, not guarantees; full fusion recovery decides quality.'}


def plans(e,overlap_pixels=None):
    cfg=e.cfg;ref=cfg['reference'];size=ref['size'];overlap=round(size*ref['overlap_ratio'])
    def make(name,length,o):
        return {'id':name,'length':length,'overlap_px':o,'stride':length-o,'overlap_ratio':o/length,
                'target_linear_scale_relative_to_reference':size/length,
                'windows':windows(e.width,e.height,length,o,e.roi),'aliases':[]}
    reference=make('reference',size,overlap)
    unique={digest(reference['windows']):reference};result=[reference]
    for length in cfg['candidates']['sizes']:
        if size/length<cfg.get('constraints',{}).get('min_target_linear_scale',0):continue
        candidate_overlaps = ([round(length*r) for r in cfg['candidates']['overlap_ratios']]
                              if cfg['candidates'].get('overlap_mode') == 'ratios'
                              else (overlap_pixels if overlap_pixels is not None else cfg['candidates']['overlap_pixels']))
        for o in candidate_overlaps:
            if overlap_pixels is not None and o>=length:continue
            if not 0<=o<length:raise ValueError(f'Invalid candidate L={length}, O={o}')
            p=make(f'L{length}_O{o}',length,o);key=digest(p['windows'])
            if key in unique:unique[key]['aliases'].append({'length':length,'overlap_px':o})
            else:unique[key]=p;result.append(p)
    dual=[]
    for spec in cfg['dual_scale_baseline']:dual+=windows(e.width,e.height,spec['size'],spec['overlap_px'],e.roi)
    dual=list({w['id']:w for w in dual}.values())
    baseline={'id':'dual_scale','windows':dual,'parameters':cfg['dual_scale_baseline']}
    for p in result+[baseline]:
        if not covered_scope(p['windows'],e.width,e.height,e.roi):raise ValueError('Plan does not cover valid scope')
    return result,baseline


def samples(count,fps,cfg):
    start=max(0,math.ceil(cfg.get('start_seconds',0)*fps))
    stop=min(count,math.floor(cfg['end_seconds']*fps)) if cfg.get('end_seconds') is not None else count
    if stop<=start:raise ValueError('Empty sampling time range')
    data=sample_frames(stop-start,cfg)
    guard=int(cfg.get('guard_frames',0))
    if guard<0:raise ValueError('guard_frames must be nonnegative')
    if guard:
        rng=np.random.default_rng(cfg['seed'])
        for split in ['calibration','validation']:
            chosen=[]
            for b in data['blocks']:
                if b['split']!=split:continue
                k=sum(b['start']<=f<b['end_exclusive'] for f in data[split])
                lo=b['start']+(guard if b['id']>0 else 0)
                hi=b['end_exclusive']-(guard if b['id']<len(data['blocks'])-1 else 0)
                if hi-lo<k:raise ValueError('Sampling guard leaves insufficient frames in a block')
                b['sample_start']=lo+start;b['sample_end_exclusive']=hi+start
                strata=np.linspace(lo,hi,k+1,dtype=int)
                chosen.extend(int(rng.integers(a,z)) for a,z in zip(strata,strata[1:]))
            data[split]=sorted(chosen)
    for split in ['calibration','validation']:data[split]=[f+start for f in data[split]]
    for b in data['blocks']:
        b['start']+=start;b['end_exclusive']+=start
    data['records']=[{'frame':f,'timestamp_s':f/fps,'split':split,
                      'block':next(b['id'] for b in data['blocks'] if b['start']<=f<b['end_exclusive'])}
                     for split in ['calibration','validation'] for f in data[split]]
    data.update(frame_indexing='zero-based',range_frames=[start,stop],seed=cfg['seed'])
    return data


def frame_report(reference,predicted,cfg):
    threshold=cfg['match_iou']
    if cfg.get('match_iou_strict',False):threshold=float(np.nextafter(threshold,np.inf))
    return compare(reference,predicted,{'match_iou':threshold,'quality_iou':threshold,'center_error_px':None})


def metrics(reports,cfg,local=False):
    n=sum(r['reference_count'] for r in reports);m=sum(r['matched'] for r in reports)
    ious=[p['iou'] for r in reports for p in r['matches']]
    minimum=cfg['min_local_reference_instances'] if local else cfg['min_reference_instances']
    sufficient=n>=minimum and n>0
    result={'reference_instances':n,'matched':m,'unmatched_reference':n-m,
            'reference_recovery':m/n if n else None,'matched_iou_median':float(np.median(ious)) if ious else None,
            'matched_iou_p10':float(np.percentile(ious,10)) if ious else None,
            'additional_detections':sum(len(r['additional_detections']) for r in reports),
            'applicable':n>0,'sufficient_samples':sufficient,
            'status':'not_applicable' if n==0 else ('ok' if sufficient else 'insufficient_samples')}
    result['passes']=bool(sufficient and m and result['reference_recovery']>=cfg['min_reference_recovery']
                          and result['matched_iou_median']>=cfg['min_iou_median']
                          and result['matched_iou_p10']>=cfg['min_iou_p10'])
    return result


def region_reports(reference,predicted,report,columns,rows,width,height):
    """Partition already global one-to-one matches by reference center; no rematching."""
    def cell(d):
        x,y=d['xywhr'][:2]
        return min(columns-1,max(0,int(x*columns/width)))+columns*min(rows-1,max(0,int(y*rows/height)))
    result=[]
    for k in range(columns*rows):
        ids={i for i,d in enumerate(reference) if cell(d)==k}
        matches=[m for m in report['matches'] if m['reference_index'] in ids]
        result.append({'region':k,'reference_count':len(ids),'matched':len(matches),'matches':matches,
                       'additional_detections':[d for d in report['additional_detections'] if cell(d)==k]})
    return result


def choose(summaries):
    passing=[s for s in summaries if s['id'] not in ('reference','dual_scale') and s['metrics']['passes']]
    ref=next(s for s in summaries if s['id']=='reference')
    if not passing:return 'reference','no_nonreference_candidate_passes'
    best=min(passing,key=lambda s:(s['mean_seconds'],s['id']))
    if best['mean_seconds']>=ref['mean_seconds']:return 'reference','no_measured_speedup'
    return best['id'],'fastest_passing_calibration_candidate'


def pareto(summaries):
    data=[s for s in summaries if s['metrics']['reference_recovery'] is not None]
    return [s['id'] for s in data if not any(t['mean_seconds']<=s['mean_seconds'] and
            t['metrics']['reference_recovery']>=s['metrics']['reference_recovery'] and
            (t['mean_seconds']<s['mean_seconds'] or t['metrics']['reference_recovery']>s['metrics']['reference_recovery'])
            for t in data)]
