import json
from pathlib import Path
import pandas as pd
r=Path('outputs/scene2_0193_segment1_roi_v2_iou010')
diag=json.loads((r/'fn_transfer_review/fn_diagnosis.json').read_text())
for name in ['C_ios_area','E_short_recovery']:
    ev=pd.read_csv(r/f'{name}_mot_events.csv');m=ev[ev.Type.isin(['MATCH','SWITCH'])]
    print(name)
    for d in diag:
        sub=m[m.OId==d['gt']]
        ranges=[]
        for e in sub.itertuples():
            f,tid=int(e.FrameId),int(e.HId)
            if ranges and ranges[-1]['id']==tid and ranges[-1]['end']==f-1:ranges[-1]['end']=f
            else:ranges.append(dict(start=f,end=f,id=tid))
        print('GT',d['gt'],'matched',len(sub),'firstlast',None if not len(sub) else [int(sub.FrameId.min()),int(sub.FrameId.max())], 'ranges',json.dumps(ranges[:14]))
