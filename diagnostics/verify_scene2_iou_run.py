import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_scene2_five_segments import verify
old=Path('outputs/scene2_0193_five_segments_entry80/segment1_0_45')
new=Path('outputs/scene2_0193_segment1_iou010')
p,s,v=verify(new)
assert s['frames']==1125
baseline=json.loads((old/'summary.json').read_text())['results']
for name in s['results']:
    with (old/f'{name}.jsonl').open() as a,(new/f'{name}.jsonl').open() as b:
        count=0
        for x,y in zip(a,b):
            x,y=json.loads(x),json.loads(y)
            assert x['frame']==y['frame'] and x['detections']==y['detections']
            count+=1
        assert count==1125
    if name.startswith(('A_','B_','C_')):
        for metric in ['mota','idf1','num_switches','num_misses','num_false_positives','num_transfers']:
            assert abs(s['results'][name][metric]-baseline[name][metric])<1e-10,(name,metric)
    else:
        events=json.loads((new/f'{name}_recovery_events.json').read_text())
        assert p['policies'][name]['min_recovery_iou']==.1
        assert all(e['iou']>=.1 for e in events if e['type']=='recovered')
        assert all(o['iou']>=.1 for e in events if e['type']=='candidate' for o in e['options'])
    print(name, {k:s['results'][name][k] for k in ['mota','idf1','num_switches','num_transfers','num_misses','num_false_positives']})
v.update(identical_old_new_detections=True,baseline_metrics_unchanged=True,all_recoveries_pass_iou_gate=True)
(new/'iou_verification.json').write_text(json.dumps(v,indent=2))
lines=['# Scene2 first45s: recovery ProbIoU >=0.10','','Ordinary associations unchanged. Dormant geometry uses last observation. All five arms reuse exactly the previous detections; truncation disabled.','','|Group|MOTA %|IDF1 %|IDSW|TRANSFER|FN|FP|','|---|---:|---:|---:|---:|---:|---:|']
for name,m in s['results'].items():
    lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_misses'])}|{int(m['num_false_positives'])}|")
(new/'IOU_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
