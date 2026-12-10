import json
from pathlib import Path
import numpy as np
r=Path('outputs/scene2_0193_five_segments_entry80/segment1_0_45')
out={}
for name in ['E_short_recovery','F_full_recovery']:
    events=json.loads((r/f'{name}_recovery_events.json').read_text())
    audits=json.loads((r/'all_recovery_audit.json').read_text())[name]
    candidates={(e['frame'],e['det_index']):e for e in events if e['type']=='candidate'}
    rows=[]
    for e in audits:
        options=candidates[(e['frame'],e['det_index'])]['options']
        x=next(x for x in options if x['id']==e['id'])
        rows.append(dict(frame=e['frame'],same_gt=e['gt_consistent'],dormant=e['from_dormant'],iou=x['iou']))
    out[name]=rows
    for threshold in [0,.05,.1,.2,.3]:
        kept=[x for x in rows if x['iou']>=threshold]
        print(name,threshold,'kept',len(kept),'sameGT',sum(x['same_gt'] is True for x in kept),'differentGT',sum(x['same_gt'] is False for x in kept))
(r/'recovery_iou_offline_audit.json').write_text(json.dumps(out,indent=2))
