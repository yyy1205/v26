import json
from pathlib import Path
import pandas as pd,numpy as np,cv2
from run_fragment_ablation_30s import load_gt,ious,save
from mixed_slice.roi import ROI
root=Path('outputs/segment3_60_90_entry_memory');source=Path('outputs/segment3_60_90_ablation')
p=json.loads((root/'protocol.json').read_text());s=json.loads((root/'summary.json').read_text())
roi=ROI(p['detector']['roi'],5120,2700);gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
records={r['frame']:r for r in map(json.loads,(source/'C_ios_area.jsonl').open())}
base=pd.read_csv(source/'corrected_gt_v4/C_ios_area_mot_events.csv')
bm=base[base.Type=='MISS'].groupby('OId').size().to_dict();output={}
for name in s['results']:
    ev=pd.read_csv(root/f'{name}_mot_events.csv');cm=ev[ev.Type=='MISS'].groupby('OId').size().to_dict()
    changes=sorted([dict(gt=int(g),old=int(bm.get(g,0)),new=int(cm.get(g,0)),delta=int(cm.get(g,0)-bm.get(g,0))) for g in set(bm)|set(cm) if bm.get(g,0)!=cm.get(g,0)],key=lambda x:-x['delta'])
    events=json.loads((root/f'{name}_recovery_events.json').read_text());bygt={}
    for e in events:
        if e['type'] not in ('internal_deferred','candidate'):continue
        f=e['frame'];ds=records[f]['detections'];d=ds[e['det_index']];sim=ious([g['xywhr'] for g in gt[f]],[d['xywhr']])
        if not len(sim) or sim.max()<.5:continue
        gid=gt[f][int(sim.argmax())]['id'];r=bygt.setdefault(gid,dict(deferred=0,candidates=[]))
        if e['type']=='internal_deferred':r['deferred']+=1
        else:r['candidates'].append(e)
    output[name]=dict(miss_changes=changes,by_gt=bygt)
save(root/'detailed_audit.json',output)
lines=['','## Per-GT miss changes (C baseline vs new rule)','', '|Group|GT|C misses|New misses|Delta|','|---|---:|---:|---:|---:|']
for name,r in output.items():
    for c in r['miss_changes']:lines.append(f"|{name}|{c['gt']}|{c['old']}|{c['new']}|{c['delta']:+d}|")
with (root/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
print(json.dumps({k:dict(miss_changes=v['miss_changes'],targets={g:v['by_gt'].get(g) for g in (505,524)}) for k,v in output.items()},indent=2))
