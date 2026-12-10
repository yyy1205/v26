"""Compare completed six-arm runs, keeping changed evaluation support explicit."""
import json
from pathlib import Path

old=Path('outputs/segment4_90_120_ablation')
new=Path('outputs/segment4_90_120_new_roi')
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
a,b=read(old/'summary.json'),read(new/'summary.json')
pa,pb=read(old/'protocol.json'),read(new/'protocol.json')
checks={k:pa[k]==pb[k] for k in ['tracker','policies','reid_sha256','gt_sha256','windows','start_frame','stop_frame_exclusive','slice_size','overlap']}
assert all(checks.values())
assert pa['source_hashes']['ultralytics/trackers/identity_recovery.py']==pb['source_hashes']['ultralytics/trackers/identity_recovery.py']
lines=['# Fourth segment: ROI comparison','',
       f"GT observations: old ROI {pa['gt_observations']}; new ROI {pb['gt_observations']}. GT XML unchanged; evaluation region expanded.",'',
       '|Group|Old FN|New FN|Old IDSW|New IDSW|Old TRANSFER|New TRANSFER|New FP|New MOTA %|New IDF1 %|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,x in b['results'].items():
    y=a['results'][name]
    lines.append(f"|{name}|{y['num_misses']:.0f}|{x['num_misses']:.0f}|{y['num_switches']:.0f}|{x['num_switches']:.0f}|{y['num_transfers']}|{x['num_transfers']}|{x['num_false_positives']:.0f}|{x['mota']*100:.4f}|{x['idf1']*100:.4f}|")
lines+=['','## Recovery pairs','']
for name in ['E_short_recovery','F_full_recovery']:
    audit=read(new/f'{name}_gt_audit.json')
    for e in audit['recoveries']:
        lines.append(f"- {name}: frame {e['frame']}, GT {e['previous_gt']} -> {e['next_gt']}, dormant={e['from_dormant']}")
(new/'ROI_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(new/'roi_comparison_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print('\n'.join(lines))
