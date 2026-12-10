"""User-confirmed four identity corrections and frozen five-arm/four-segment reevaluation."""
import json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd,motmetrics as mm
from mixed_slice.roi import ROI
from run_fragment_ablation_30s import load_gt,ious,save

BASE=Path('outputs/four_segments_newroi_entry80_gt7')
OUT=BASE/'corrected_gt_v8';OUT.mkdir(exist_ok=True)
assert not (OUT/'summary.json').exists(),'Preserve completed results'
previous=Path('outputs/segment4_90_120_entry80/corrected_gt_v7/mota_corrected_v7.xml')
mapping={173:170,174:471,181:176,190:187}
tree=ET.parse(previous);root=tree.getroot()
before=Counter((mapping.get(int(t.get('id')),int(t.get('id'))),ET.tostring(n)) for t in root.findall('track') for n in t)
for old,new in mapping.items():
    dst=root.find(f"track[@id='{new}']");src=root.find(f"track[@id='{old}']")
    assert dst is not None and src is not None and dst.get('label')==src.get('label')
    assert not ({n.get('frame') for n in dst}&{n.get('frame') for n in src})
    dst.extend(list(src));dst[:]=sorted(dst,key=lambda n:int(n.get('frame')));root.remove(src)
after=Counter((int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
assert before==after,'Unexpected annotation change'
for t in root.findall('track'):
    frames=[n.get('frame') for n in t];assert len(frames)==len(set(frames))
path=OUT/'mota_corrected_v8.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=dict(parent_gt=str(previous),parent_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
    corrected_gt=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mapping=mapping,
    reason='User confirmed four GT identity splits after reviewing labeled wide-context images.',
    validation='All annotation nodes, geometry, visibility and frame coverage preserved; no interpolation or new boxes.')
save(OUT/'gt_correction.json',manifest)
names=['A_nms','B_ios_conf','C_ios_area','E_short_recovery','F_full_recovery']
metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses']
mh=mm.metrics.create();segments={};audits={}
for i in range(4):
    label=f'segment{i+1}_{i*30}_{(i+1)*30}';folder=BASE/label;dest=OUT/label;dest.mkdir(exist_ok=True)
    p=json.loads((folder/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
    gt=load_gt(p['stop_frame_exclusive'],roi,path);oldgt=load_gt(p['stop_frame_exclusive'],roi,previous)
    assert all(len(gt[f])==len(oldgt[f]) for f in range(p['start_frame'],p['stop_frame_exclusive']))
    p.update(gt=str(path),gt_sha256=manifest['sha256'],frozen_prediction_source=str(folder),evaluation_only=True)
    save(dest/'protocol.json',p);groups={};audits[label]={}
    for name in names:
        source=folder/f'{name}.jsonl';acc=mm.MOTAccumulator(auto_id=False);count=0
        for line in source.open():
            row=json.loads(line);f=row['frame'];g=gt[f];ts=row['tracks']
            assert f==p['start_frame']+count and len({x['id'] for x in g})==len(g)
            sim=ious([x['xywhr'] for x in g],[t[:5] for t in ts]);dist=1-sim;dist[sim<.5]=np.nan
            acc.update([x['id'] for x in g],[int(t[5]) for t in ts],dist,frameid=f);count+=1
        assert count==p['frames']
        m=mh.compute(acc,metrics=metrics,name=name).iloc[0].to_dict()
        m.update(num_transfers=int((acc.events.Type=='TRANSFER').sum()),prediction_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        groups[name]=m;acc.events.to_csv(dest/f'{name}_mot_events.csv')
        if name.startswith(('E_','F_')):
            df=acc.events.reset_index();matches=df[df.Type.isin(['MATCH','SWITCH'])];audit=[]
            for e in json.loads((folder/f'{name}_recovery_events.json').read_text()):
                if e['type']!='recovered':continue
                h=matches[matches.HId==e['id']];b=h[h.FrameId<e['frame']];a=h[h.FrameId>=e['frame']]
                old=None if b.empty else int(b.iloc[-1].OId);new=None if a.empty else int(a.iloc[0].OId)
                audit.append(dict(e,previous_gt=old,next_gt=new,gt_consistent=None if old is None or new is None else old==new))
            audits[label][name]=audit;save(dest/f'{name}_gt_audit.json',audit)
        print(label,name,json.dumps(m),flush=True)
    segments[label]=dict(frames=p['frames'],results=groups);save(dest/'summary.json',segments[label])
    save(OUT/'progress.json',dict(completed_segments=i+1,total_segments=4))
overall={}
for name in names:
    dfs=[pd.read_csv(OUT/f'segment{i+1}_{i*30}_{(i+1)*30}'/f'{name}_mot_events.csv',index_col=['FrameId','Event']) for i in range(4)]
    m=mh.compute_many(dfs,names=list(segments),metrics=metrics,generate_overall=True).loc['OVERALL'].to_dict()
    m['num_transfers']=sum(int((d.Type=='TRANSFER').sum()) for d in dfs);overall[name]=m
save(OUT/'summary.json',dict(segments=segments,overall=overall,gt_correction=manifest,recovery_audits=audits,
    note='All20 frozen predictions reevaluated with GT v8. Detector/tracker outputs untouched.'))
lines=['# Four segments reevaluated with GT v8','',
       'GT173->170, GT174->471, GT181->176, GT190->187. All existing boxes preserved; no gap interpolation. Lightweight model;1600/20%;8D;new ROI;startup10;entry80/exit60;no truncation.','']
for label,groups in [(label,s['results']) for label,s in segments.items()]+[('Overall',overall)]:
    lines += [f'## {label}','','|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in groups.items():lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
    lines.append('')
(OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');save(OUT/'progress.json',dict(completed_segments=4,total_segments=4,finished=True))
print('ALL COMPLETED',json.dumps(overall),flush=True)
