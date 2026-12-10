"""Read-only trajectory diagnostics. Thresholds flag candidates, not proven errors."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/yolo26-obb_20261115_212025/jump_diagnostics'
OUT.mkdir(exist_ok=True)

def stats(a):
    a = np.asarray(a)
    return dict(zip(['median','p95','p99','max'], map(float,np.percentile(a,[50,95,99,100])))) if len(a) else {}

def analyze(folder):
    p = ROOT/'outputs'/folder
    df=pd.read_csv(p/'track_result.txt',header=None,usecols=range(8),names=['frame','id','x','y','w','h','angle','score'])
    assert not df.duplicated(['frame','id']).any()
    assert np.isfinite(df.to_numpy()).all() and (df[['w','h']]>0).all().all()
    df=df.sort_values(['id','frame']).reset_index(drop=True)
    prev=df.groupby('id').shift()
    dt=df.frame-prev.frame
    angle=np.rad2deg(df.angle-prev.angle)
    circular=(angle+90)%180-90
    distance=np.hypot(df.x-prev.x,df.y-prev.y)
    size=np.maximum.reduce([df.w/prev.w,prev.w/df.w,df.h/prev.h,prev.h/df.h])
    ev=pd.DataFrame({'id':df.id,'from_frame':prev.frame,'to_frame':df.frame,'gap_frames':dt-1,'center_px':distance,'center_in_previous_lengths':distance/prev.w,'size_factor':size,'angle_delta_deg':angle,'periodic_delta_deg':circular,'angle_before_deg':np.rad2deg(prev.angle),'angle_after_deg':np.rad2deg(df.angle),'w_before':prev.w,'w_after':df.w,'h_before':prev.h,'h_after':df.h,'score':df.score})
    step=(dt==1)
    gaps=(dt>1)
    # Three consecutive observations: deviation from constant center velocity.
    dx=df.x-prev.x; dy=df.y-prev.y
    old_dx=dx.groupby(df.id).shift();old_dy=dy.groupby(df.id).shift()
    triple=step & step.groupby(df.id).shift(fill_value=False)
    accel=np.hypot(dx-old_dx,dy-old_dy)
    ev['center_second_difference_px']=np.where(triple,accel,np.nan)
    result={'rows':len(df),'ids':int(df.id.nunique()),'frames':[int(df.frame.min()),int(df.frame.max())],'adjacent_pairs':int(step.sum()),'gap_pairs':int(gaps.sum()),'max_missing_frames':int((dt[gaps]-1).max()) if gaps.any() else 0,
      'adjacent_angle_abs_deg':stats(abs(circular[step])), 'adjacent_direct_angle_abs_deg':stats(abs(angle[step])),
      'adjacent_center_px':stats(distance[step]),'adjacent_size_factor':stats(size[step]),'center_second_difference_px':stats(accel[triple])}
    result['adjacent_counts']={**{f'angle_gt_{t}deg':int((step & (abs(circular)>t)).sum()) for t in [5,10,20,45]},'direct_angle_gt_90deg':int((step & (abs(angle)>90)).sum()),'center_gt_20px':int((step & (distance>20)).sum()),'center_gt_half_length':int((step & (distance/prev.w>.5)).sum()),'size_gt_1.2':int((step & (size>1.2)).sum()),'size_gt_1.5':int((step & (size>1.5)).sum()),'second_difference_gt_10px':int((triple & (accel>10)).sum())}
    result['gap_angle_abs_deg']=stats(abs(circular[gaps]))
    def records(mask,key,n=10):
        return ev[mask].assign(rank_value=abs(ev[key])).nlargest(n,'rank_value').drop(columns='rank_value').fillna(0).to_dict('records')
    result['largest_angle_events']=records(step,'periodic_delta_deg')
    result['largest_center_events']=records(step,'center_px')
    result['largest_size_events']=records(step,'size_factor')
    result['gap_events']=records(gaps,'gap_frames',1000)
    # CSV is subsampled every three video frames, so analyze only dt=3 here.
    if folder.endswith('212025'):
        csv=pd.read_csv(p/'track_output.csv',usecols=['frame_id','track_id','angle_deg','angle_raw_deg','angle_continuous_deg'])
        csv=csv.sort_values(['track_id','frame_id'])
        d=csv.groupby('track_id').diff(); mask=d.frame_id==3
        result['csv_three_frame_pairs']=int(mask.sum())
        result['csv_angles']={}
        for col in ['angle_deg','angle_raw_deg','angle_continuous_deg']:
            a=d.loc[mask,col]; per=(a+90)%180-90
            result['csv_angles'][col]={'direct_abs_deg':stats(abs(a)),'periodic_abs_deg':stats(abs(per)),'direct_gt90':int((abs(a)>90).sum()),'boundary_only_gt90_periodic_lt5':int(((abs(a)>90)&(abs(per)<5)).sum())}
        result['csv_wrapped_examples']=csv.loc[mask & (abs(d.angle_deg)>90)].head(5).to_dict('records')
    (OUT/(folder+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(folder,json.dumps({k:v for k,v in result.items() if 'events' not in k},ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    for folder in ['yolo26-obb_20261115_212025','yolo26-obb_20260805_192534']:
        analyze(folder)
