"""Verify the approved four-portal first-segment experiment and summarize it."""
import json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from run_scene2_five_segments import verify

root=Path('outputs/scene2_0193_segment1_roi_v2_iou010')
p,s,v=verify(root)
assert p['frames']==1125 and p['slice_size']==1600 and p['overlap']==.2
assert p['gt_observations']==114136
roi=root/'inputs/scene2_0193_roi_user_v2.json'
portals=root/'inputs/scene2_0193_portals_user_v2.json'
assert hashlib.sha256(roi.read_bytes()).hexdigest()==p['roi_sha256']
assert hashlib.sha256(portals.read_bytes()).hexdigest()==p['exit_annotations_sha256']
assert p['gt_sha256']==hashlib.sha256(Path(p['gt']).read_bytes()).hexdigest()
regions=json.loads(portals.read_text())
assert len(regions['entries'])==len(regions['exits'])==4
assert regions['entries']==regions['exits']
red=regions['entries'][0]
assert red['id']=='X1' and len(red['points'])==13
assert red['points'][0]==[2134,840] and red['points'][-1]==[2973,429]
for source,sha in p['source_hashes'].items():assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==sha
events={};all_transfers={};misses={};comparisons={}
for name in p['variants']:
    ev=pd.read_csv(root/f'{name}_mot_events.csv');events[name]=ev
    misses[name]=ev[ev.Type=='MISS'].groupby('OId').size().to_dict()
    if name.startswith(('E_','F_')):
        policy=p['policies'][name]
        assert policy['custom_entry_regions']==regions['entries']
        assert policy['custom_exit_regions']==regions['exits']
        assert policy['min_recovery_iou']==.1
        audit=json.loads((root/f'{name}_recovery_events.json').read_text())
        assert all(e['iou']>=.1 for e in audit if e['type']=='recovered')
        matches=ev[ev.Type.isin(['MATCH','SWITCH'])];transfers=[]
        recovered=[e for e in audit if e['type']=='recovered']
        for e in ev[ev.Type=='TRANSFER'].itertuples():
            f,tid,g=int(e.FrameId),int(e.HId),int(e.OId)
            hist=matches[(matches.HId==tid)&(matches.FrameId<f)]
            rec=[x for x in recovered if x['id']==tid and x['frame']<=f]
            transfers.append(dict(frame=f,seconds=f/p['fps'],pred=tid,previous_gt=int(hist.iloc[-1].OId) if len(hist) else None,
                gt=g,previous_match_frame=int(hist.iloc[-1].FrameId) if len(hist) else None,recovery=rec[-1] if rec else None))
        all_transfers[name]=transfers
        bm=misses['C_ios_area'];cm=misses[name]
        comparisons[name]=sorted([dict(gt=int(g),baseline_fn=int(bm.get(g,0)),recovery_fn=int(cm.get(g,0)),
            delta=int(cm.get(g,0)-bm.get(g,0))) for g in set(bm)|set(cm) if bm.get(g,0)!=cm.get(g,0)],key=lambda e:-e['delta'])
v.update(four_entries_and_exits_verified=True,entire_red_boundary_is_portal=True,
    frozen_roi_and_gt_hashes_verified=True,recovery_iou_gate_verified=True,source_hashes_verified=True)
(root/'roi_v2_verification.json').write_text(json.dumps(v,indent=2))
(root/'transfer_diagnosis.json').write_text(json.dumps(all_transfers,indent=2))
(root/'per_gt_miss_changes.json').write_text(json.dumps(comparisons,indent=2))
lines=['# Scene2 first45s: approved ROI v2 and four entry/exit regions','',
    'Lightweight model,8D,slice1600,overlap20%,startup10,entry80px,exit60px,Lost120frames,recovery ProbIoU>=0.10. Truncation scoring/filtering disabled. X1 covers the entire new red boundary. All arms use the same new ROI. GT observations114136; old ROI126983, so raw cross-ROI FN counts have different denominators.','',
    '|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
for name,m in s['results'].items():
    lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
    print(name,{k:m[k] for k in ['mota','idf1','num_switches','num_transfers','num_misses','num_false_positives']})
lines+=['','See roi_v2_verification.json, input_verification.json, transfer_diagnosis.json and per_gt_miss_changes.json for audit evidence.']
(root/'ROI_V2_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('VERIFIED',json.dumps(v))
