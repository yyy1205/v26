"""Locate MOT switch events in saved lightweight ablation outputs; no inference."""
import json
from pathlib import Path
import numpy as np
import motmetrics as mm
from run_fragment_ablation_30s import load_gt, ious
from mixed_slice.roi import ROI

root=Path('outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned')
p=json.loads((root/'protocol.json').read_text())
roi=ROI(dict(path=p['roi'],mode='filter_only',feather=51,blur_kernel=101),p['width'],p['height'])
gt=load_gt(p['frames'],roi)
result={}
for name in ['C_ios_area','F_full']:
    acc=mm.MOTAccumulator(auto_id=True)
    history={}
    for line in (root/f'{name}.jsonl').open():
        r=json.loads(line);f=r['frame'];targets=gt[f];tracks=r['tracks']
        sim=ious([g['xywhr'] for g in targets],[t[:5] for t in tracks])
        dist=1-sim;dist[sim<.5]=np.nan
        acc.update([g['id'] for g in targets],[int(t[5]) for t in tracks],dist)
    events=acc.events
    switches=events[events.Type=='SWITCH']
    details=[]
    for index,row in switches.iterrows():
        f=int(index[0]);gid=int(row.OId)
        prior=events[(events.OId==gid)&events.Type.isin(['MATCH','SWITCH','MISS'])]
        prior=prior[prior.index.get_level_values(0)<=f]
        details.append(dict(frame=f,seconds=f/p['fps'],gt_id=gid,new_id=int(row.HId),
                            history=[dict(frame=int(idx[0]),type=str(v.Type),id=None if np.isnan(v.HId) else int(v.HId)) for idx,v in prior.tail(45).iterrows()]))
    result[name]=details
(root/'idsw_diagnosis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
