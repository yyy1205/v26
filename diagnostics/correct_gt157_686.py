# -*- coding: utf-8 -*-
"""User-confirmed identity correction; preserve source snapshots and visibility gaps."""
import json,hashlib,copy
import xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/scene2_0193_segment1_roi_v2_iou010/inputs/mota02.xml'
OUT=ROOT/'outputs/scene2_0193_gt_corrected_v3';OUT.mkdir(exist_ok=True)
DST=OUT/'mota02_corrected_v3.xml'
original=SRC.read_bytes();tree=ET.parse(SRC);root=tree.getroot()
tracks={int(t.get('id')):t for t in root.findall('track')}
a,b=tracks[157],tracks[686];assert a.get('label')==b.get('label')=='car'
nodes=lambda t:[n for n in t if n.tag in ('box','polygon')]
old_a=nodes(a);old_b=nodes(b)
assert max(int(n.get('frame')) for n in old_a)<min(int(n.get('frame')) for n in old_b)
before={int(t.get('id')):ET.tostring(t) for t in root.findall('track')}
for n in old_b:a.append(copy.deepcopy(n))
root.remove(b)
tree.write(DST,encoding='utf-8',xml_declaration=True)
check=ET.parse(DST).getroot();after={int(t.get('id')):t for t in check.findall('track')}
assert 686 not in after and len(after)==len(before)-1
assert [n.attrib for n in nodes(after[157])]==[n.attrib for n in old_a+old_b]
assert all(ET.tostring(t)==before[i] for i,t in after.items() if i!=157)
assert SRC.read_bytes()==original
audit=dict(source=str(SRC),source_sha256=hashlib.sha256(original).hexdigest(),corrected=str(DST),corrected_sha256=hashlib.sha256(DST.read_bytes()).hexdigest(),user_confirmed=True,identity_merge={'686':157},class_label='car',original_gt157_nodes=len(old_a),original_gt686_nodes=len(old_b),all_other_tracks_unchanged=True,all_boxes_and_visibility_flags_unchanged=True,note='Only merge identities. Preserve outside flags, occlusion gaps, geometry and classes. Historical experiment metrics use the original GT and are not rewritten.')
(OUT/'correction_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
(OUT/'README.txt').write_text('User-confirmed correction: GT686 is merged into GT157.\nUse mota02_corrected_v3.xml for subsequent evaluation.\nOriginal input snapshots are retained. Existing experiment metrics have not been recomputed.\nVisibility gaps and all box coordinates are unchanged.\n',encoding='utf8')
print(json.dumps(audit,ensure_ascii=False))
