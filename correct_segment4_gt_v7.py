"""Merge user-confirmed GT546 into GT336 and rescore frozen entry60/80 predictions."""
import json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np,motmetrics as mm
from mixed_slice.roi import ROI
from run_fragment_ablation_30s import load_gt,ious,save

out=Path('outputs/segment4_90_120_entry80/corrected_gt_v7');out.mkdir(exist_ok=True)
assert not (out/'summary.json').exists(),'Preserve completed results'
previous=Path('outputs/segment4_90_120_new_roi/corrected_gt_v6/mota_corrected_v6.xml')
tree=ET.parse(previous);root=tree.getroot()
before=Counter((336 if t.get('id')=='546' else int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
dst=root.find("track[@id='336']");src=root.find("track[@id='546']")
assert dst is not None and src is not None and dst.get('label')==src.get('label')
assert not ({n.get('frame') for n in dst}&{n.get('frame') for n in src})
dst.extend(list(src));dst[:]=sorted(dst,key=lambda n:int(n.get('frame')));root.remove(src)
after=Counter((int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
assert before==after,'Geometry or visibility changed'
path=out/'mota_corrected_v7.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=dict(parent=str(previous),parent_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),corrected=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mapping={546:336},reason='User confirmed same vehicle before/after tree occlusion.',validation='Every annotation node preserved; identity only; inherits v6.')
save(out/'gt_correction.json',manifest)
results={};mh=mm.metrics.create()
for run,folder in [('entry60',Path('outputs/segment4_90_120_new_roi')),('entry80',out.parent)]:
    p=json.loads((folder/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
    gt=load_gt(p['stop_frame_exclusive'],roi,path);old=load_gt(p['stop_frame_exclusive'],roi,previous)
    assert all(len(gt[f])==len(old[f]) for f in range(p['start_frame'],p['stop_frame_exclusive']))
    dest=out/run;dest.mkdir(exist_ok=True);results[run]={}
    for name in p['variants']:
        acc=mm.MOTAccumulator(auto_id=False);source=folder/f'{name}.jsonl';count=0
        for line in source.open():
            row=json.loads(line);f=row['frame'];g=gt[f];ts=row['tracks']
            assert f==p['start_frame']+count and len({x['id'] for x in g})==len(g)
            sim=ious([x['xywhr'] for x in g],[t[:5] for t in ts]);dist=1-sim;dist[sim<.5]=np.nan
            acc.update([x['id'] for x in g],[int(t[5]) for t in ts],dist,frameid=f);count+=1
        assert count==p['frames']
        m=mh.compute(acc,metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
        m.update(num_transfers=int((acc.events.Type=='TRANSFER').sum()),prediction_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        results[run][name]=m;acc.events.to_csv(dest/f'{name}_mot_events.csv');print(run,name,json.dumps(m),flush=True)
save(out/'summary.json',dict(results=results,gt_correction=manifest,note='Frozen predictions; same new ROI; GT v7.'))
lines=['# GT v7 rescoring','', 'GT546 merged into GT336 after user confirmation. Geometry unchanged.','', '|Run|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for run,groups in results.items():
    for name,m in groups.items():lines.append(f"|{run}|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
