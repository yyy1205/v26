import json
from pathlib import Path
r=Path('outputs/scene2_0193_segment1_roi_v2_iou010')
details=json.loads((r/'fn_transfer_review/fn_frame_details.json').read_text())
events=json.loads((r/'E_short_recovery_recovery_events.json').read_text())
for g,tid,lo,hi in [(681,718,286,425),(684,844,425,580),(688,None,710,835)]:
    ds=details[str(g)];print('GT',g)
    for x in ds:
        if not lo<=x['frame']<=hi:continue
        if x['log_types'] or (x['frame']%10==0):
            if x['frame'] in [lo,hi] or 'entry_remembered' in x['log_types'] or 'entry_memory_birth' in x['log_types'] or 'internal_deferred' in x['log_types'] or x['frame']%20==0:
                print(x['frame'],'conf',None if x['conf'] is None else round(x['conf'],3),'portal',None if x['portal'] is None else x['portal']['allowed'],'cls',x['det_cls'], 'E_miss',x['E_miss'],'log',x['log_types'])
    if tid:print('old-ID-events',[e for e in events if e.get('id')==tid and e['type'] in ['expired_removed','exit_removed','custom_exit_confirmed','recovered']])
fe=json.loads((r/'F_full_recovery_recovery_events.json').read_text())
print('TRANSFER_ID395_events',[e for e in fe if e.get('id')==395 and e['type'] in ['archived','recovered','exit_removed','custom_exit_confirmed']])
for g in [681,684]:
    ds=details[str(g)]
    first=next(d for d in ds if 'internal_deferred' in d['log_types'])
    print('FIRST_DEFERRED',g,'frame',first['frame'],'logs',[e for e in events if e['frame']==first['frame'] and e.get('det_index')==first['det_index']])
