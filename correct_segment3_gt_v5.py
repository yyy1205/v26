"""Merge five user-confirmed identity splits, preserving every annotation node."""
import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import motmetrics as mm
from run_fragment_ablation_30s import load_gt,ious,save
from mixed_slice.roi import ROI

base=Path('outputs/segment3_60_90_ablation')
out=Path('outputs/segment3_60_90_entry_memory/corrected_gt_v5')
out.mkdir(exist_ok=True)
if (out/'summary.json').exists():raise RuntimeError('Preserve completed results')
previous=base/'corrected_gt_v4/mota_corrected_v4.xml'
mapping={235:231,514:237,527:248,448:263,290:288}
tree=ET.parse(previous);root=tree.getroot()
before=sorted((mapping.get(int(t.get('id')),int(t.get('id'))),ET.tostring(n)) for t in root.findall('track') for n in t)
for old,new in mapping.items():
    dest,src=[root.find(f"track[@id='{i}']") for i in (new,old)]
    assert dest is not None and src is not None and dest.get('label')==src.get('label')
    assert not ({n.get('frame') for n in dest}&{n.get('frame') for n in src}),f'Overlapping annotations: {old}->{new}'
    dest.extend(list(src));dest[:]=sorted(dest,key=lambda n:int(n.get('frame')));root.remove(src)
after=sorted((int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
assert before==after,'Only identities may change'
path=out/'mota_corrected_v5.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=dict(parent_gt=str(previous),parent_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
    corrected_gt=str(path),corrected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mapping=mapping,
    reason='User confirmed all five GT splits after reviewing directly labeled GT/prediction images.',
    scope='Identity only. All annotation geometry, visibility flags and frame coverage preserved; inherits v4.')
save(out/'gt_correction.json',manifest)
p=json.loads((base/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
gt=load_gt(p['stop_frame_exclusive'],roi,path);oldgt=load_gt(p['stop_frame_exclusive'],roi,previous)
assert all(len(gt[f])==len(oldgt[f]) for f in range(p['start_frame'],p['stop_frame_exclusive']))
runs={'original_ablation':base,'image_edge':Path('outputs/segment3_60_90_image_edge'),
      'entry_memory':Path('outputs/segment3_60_90_entry_memory')}
results={};mh=mm.metrics.create()
for run,folder in runs.items():
    summary=json.loads((folder/'summary.json').read_text());dest=out/run;dest.mkdir(exist_ok=True)
    results[run]={}
    for name in summary['results']:
        source=folder/f'{name}.jsonl';acc=mm.MOTAccumulator(auto_id=False);count=0
        for line in source.open():
            r=json.loads(line);f=r['frame'];g=gt[f];tracks=r['tracks']
            assert f==p['start_frame']+count and len({x['id'] for x in g})==len(g)
            sim=ious([x['xywhr'] for x in g],[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
            acc.update([x['id'] for x in g],[int(t[5]) for t in tracks],dist,frameid=f);count+=1
        assert count==899
        m=mh.compute(acc,metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
        m['num_transfers']=int((acc.events.Type=='TRANSFER').sum())
        m['prediction_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        results[run][name]=m;acc.events.to_csv(dest/f'{name}_mot_events.csv')
        print(run,name,json.dumps(m),flush=True)
save(out/'summary.json',dict(frames=899,results=results,gt_correction=manifest,note='Frozen predictions rescored; no tracker or detector rerun.'))
lines=['# GT v5：五处身份修正后的统一评分','',
       '用户确认合并：235→231、514→237、527→248、448→263、290→288。仅修改身份，保留全部框坐标、角度、可见性及帧覆盖。继承v4修正。',
       '以下各组使用同一份GT v5，复用原有预测文件重新评分，未重跑检测或跟踪。','',
       '|实验|组别|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for run,groups in results.items():
    for name,m in groups.items():
        lines.append(f"|{run}|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
