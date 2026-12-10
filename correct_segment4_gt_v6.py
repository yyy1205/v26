"""User-confirmed nine GT corrections; rescore frozen predictions for both ROIs."""
import json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np,motmetrics as mm
from mixed_slice.roi import ROI
from run_fragment_ablation_30s import load_gt,ious,save

out=Path('outputs/segment4_90_120_new_roi/corrected_gt_v6');out.mkdir(exist_ok=True)
assert not (out/'summary.json').exists(),'Preserve completed results'
previous=Path('outputs/segment3_60_90_entry_memory/corrected_gt_v5/mota_corrected_v5.xml')
tree=ET.parse(previous);root=tree.getroot()
pairs=[(240,296),(250,309),(437,319),(296,531),(312,318),(322,325),(232,346),(356,360),(363,365)]
mapping={296:240,531:240,309:250,319:437,318:312,325:322,346:232,360:356,365:363}
before=Counter((mapping.get(int(t.get('id')),int(t.get('id'))),ET.tostring(n)) for t in root.findall('track') for n in t)
removed=[]
# Keep the later segment's complete box in the three confirmed overlapping tails.
for old,new in pairs:
    dest=root.find(f"track[@id='{mapping.get(old,old)}']")
    src=root.find(f"track[@id='{new}']")
    assert dest is not None and src is not None and dest.get('label')==src.get('label')
    overlap={n.get('frame') for n in dest}&{n.get('frame') for n in src}
    assert not overlap or (old,new) in pairs[:3]
    for n in list(dest):
        if n.get('frame') in overlap:
            removed.append(dict(original_id=old,canonical_id=int(dest.get('id')),attributes=dict(n.attrib)))
            before[(int(dest.get('id')),ET.tostring(n))]-=1
            dest.remove(n)
    dest.extend(list(src));dest[:]=sorted(dest,key=lambda n:int(n.get('frame')));root.remove(src)
after=Counter((int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
assert +before==after,'Unexpected annotation mutation'
for t in root.findall('track'):
    fs=[n.get('frame') for n in t];assert len(fs)==len(set(fs))
path=out/'mota_corrected_v6.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=dict(parent=str(previous),parent_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
    corrected=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),confirmed_pairs=pairs,mapping=mapping,
    removed_overlap_nodes=removed,removed_visible_boxes=sum(n['attributes'].get('outside')!='1' for n in removed),
    explicitly_unchanged_pairs=[[224,306],[474,283]],other_unchanged_pairs=[[253,306],[490,306]],
    validation='All remaining annotation nodes preserved byte-for-byte; only track identities and confirmed duplicate tails changed.')
save(out/'gt_correction.json',manifest)
mh=mm.metrics.create();results={};audits={}
for run,folder in [('old_roi',Path('outputs/segment4_90_120_ablation')),('new_roi',out.parent)]:
    p=json.loads((folder/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
    gt=load_gt(p['stop_frame_exclusive'],roi,path);dest=out/run;dest.mkdir(exist_ok=True)
    results[run]={};audits[run]={}
    for name in p['variants']:
        acc=mm.MOTAccumulator(auto_id=False);source=folder/f'{name}.jsonl';count=0
        for line in source.open():
            row=json.loads(line);f=row['frame'];g=gt[f];ts=row['tracks']
            assert f==p['start_frame']+count and len({x['id'] for x in g})==len(g)
            sim=ious([x['xywhr'] for x in g],[t[:5] for t in ts]);dist=1-sim;dist[sim<.5]=np.nan
            acc.update([x['id'] for x in g],[int(t[5]) for t in ts],dist,frameid=f);count+=1
        assert count==p['frames']
        m=mh.compute(acc,metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
        m.update(num_transfers=int((acc.events.Type=='TRANSFER').sum()),prediction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gt_observations=sum(len(gt[f]) for f in range(p['start_frame'],p['stop_frame_exclusive'])))
        results[run][name]=m;acc.events.to_csv(dest/f'{name}_mot_events.csv')
        if name.startswith(('E_','F_')):
            ev=json.loads((folder/f'{name}_recovery_events.json').read_text());df=acc.events.reset_index();matches=df[df.Type.isin(['MATCH','SWITCH'])];aa=[]
            for e in ev:
                if e['type']!='recovered':continue
                hist=matches[matches.HId==e['id']];prior=hist[hist.FrameId<e['frame']];future=hist[hist.FrameId>=e['frame']]
                aa.append(dict(e,previous_gt=None if prior.empty else int(prior.iloc[-1].OId),next_gt=None if future.empty else int(future.iloc[0].OId)))
            audits[run][name]=aa
        print(run,name,json.dumps(m),flush=True)
save(out/'summary.json',dict(results=results,gt_correction=manifest,recovery_audits=audits,note='Frozen predictions; no detector/tracker rerun. Each run retains its original ROI.'))
lines=['# GT v6 rescoring','', 'Nine user-confirmed GT corrections. Unchanged predictions; original run ROIs retained.','', '|Run|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for run,groups in results.items():
    for name,m in groups.items():lines.append(f"|{run}|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
