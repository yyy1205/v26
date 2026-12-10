"""User-confirmed four identity merges; rescore frozen third-segment tracks."""
import json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,motmetrics as mm
from run_fragment_ablation_30s import load_gt,ious,save
from mixed_slice.roi import ROI

source=Path('outputs/segment3_60_90_ablation')
out=source/'corrected_gt_v4';out.mkdir(exist_ok=True)
previous=Path('outputs/identity_recovery_slim1600r20_8d/corrected_gt_v3/mota_corrected_v3.xml')
tree=ET.parse(previous);root=tree.getroot();mapping={267:490,270:145,280:104,281:512}
before=sorted((mapping.get(int(t.get('id')),int(t.get('id'))),ET.tostring(n)) for t in root.findall('track') for n in t)
for old,new in mapping.items():
    a,b=[root.find(f"track[@id='{i}']") for i in (new,old)]
    assert a is not None and b is not None and a.get('label')==b.get('label')
    assert not ({n.get('frame') for n in a}&{n.get('frame') for n in b}), 'Overlapping frames require manual resolution'
    a.extend(list(b));a[:]=sorted(a,key=lambda n:int(n.get('frame')));root.remove(b)
after=sorted((int(t.get('id')),ET.tostring(n)) for t in root.findall('track') for n in t)
assert before==after
path=out/'mota_corrected_v4.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=dict(parent_gt=str(previous),parent_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
    corrected_gt=str(path),corrected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mapping=mapping,
    reason='User confirmed four GT identity splits after reviewing third-segment transfer visualizations.',
    scope='Identity merges only; preserve geometry, outside flags, missing frames and all previous v3 fixes. No prediction boxes copied.')
save(out/'gt_correction.json',manifest)
p=json.loads((source/'protocol.json').read_text());s=json.loads((source/'summary.json').read_text())
roi=ROI(p['detector']['roi'],5120,2700);gt=load_gt(p['stop_frame_exclusive'],roi,path)
oldgt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
assert all(len(gt[f])==len(oldgt[f]) for f in range(p['start_frame'],p['stop_frame_exclusive']))
mh=mm.metrics.create();results={}
for name,original in s['results'].items():
    acc=mm.MOTAccumulator(auto_id=False);count=0
    for line in (source/f'{name}.jsonl').open():
        r=json.loads(line);f=r['frame'];g=gt[f];tracks=r['tracks']
        assert f==p['start_frame']+count and len({x['id'] for x in g})==len(g)
        sim=ious([x['xywhr'] for x in g],[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
        acc.update([x['id'] for x in g],[int(t[5]) for t in tracks],dist,frameid=f);count+=1
    assert count==s['frames']
    m=mh.compute(acc,metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
    m['num_transfers']=int((acc.events.Type=='TRANSFER').sum());results[name]=m
    acc.events.to_csv(out/f'{name}_mot_events.csv')
    print(name,json.dumps(m),flush=True)
save(out/'summary.json',dict(frames=s['frames'],results=results,gt_correction=manifest,
    note='Rescored original predictions with old ROI-boundary portal rule; not a rerun of the new image-edge rule.'))
lines=['# 第三段GT身份修正后评分','',
    '经用户确认，将GT267→490、270→145、280→104、281→512合并；继承第一段v3修订。原始GT和旧结果保留。',
    '本版仅修正身份，框缩短和缺标尚未进行几何重标。六组均复用原预测，仅重新评分；不是新出入口规则的实验结果。','',
    '|组别|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
for name,m in results.items():
    lines.append(f"|{name}|{m['mota']*100:.4f}|{m['idf1']*100:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
