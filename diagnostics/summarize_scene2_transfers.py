import json,xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
r=Path('outputs/scene2_0193_five_segments_entry80/segment1_0_45')
p=json.loads((r/'protocol.json').read_text())
visible={int(t.get('id')):{int(b.get('frame')) for b in t.findall('box') if b.get('outside','0')=='0'} for t in ET.parse(p['gt']).getroot().findall('track')}
summary={}
for name in ['E_short_recovery','F_full_recovery']:
    ev=pd.read_csv(r/f'{name}_mot_events.csv');m=ev[ev.Type.isin(['MATCH','SWITCH'])]
    rec=[x for x in json.loads((r/f'{name}_recovery_events.json').read_text()) if x['type']=='recovered']
    rows=[]
    for e in ev[ev.Type=='TRANSFER'].itertuples():
        f,tid,g=int(e.FrameId),int(e.HId),int(e.OId)
        hist=m[(m.HId==tid)&(m.FrameId<f)];old=int(hist.iloc[-1].OId) if len(hist) else None
        rs=[x for x in rec if x['id']==tid and x['frame']<=f];x=rs[-1] if rs else None
        common=sorted(t for t in visible.get(old,set())&visible[g] if 0<=t<1125)
        rows.append(dict(frame=f,seconds=f/25,old_gt=old,new_gt=g,pred=tid,recovery_frame=x['frame'] if x else None,similarity=x['similarity'] if x else None,margin=x['margin'] if x else None,dormant=x['from_dormant'] if x else None,coexist_frames=len(common),first_coexist=common[0] if common else None))
    summary[name]=rows
    print(name,'transfers',len(rows),'GT pairs coexist',sum(x['coexist_frames']>0 for x in rows),'recovered within2f',sum(x['recovery_frame'] is not None and x['frame']-x['recovery_frame']<=2 for x in rows),'dormant',sum(x['dormant'] is True for x in rows))
    print(json.dumps(rows[:6],indent=2))
(r/'transfer_diagnosis.json').write_text(json.dumps(summary,indent=2))
