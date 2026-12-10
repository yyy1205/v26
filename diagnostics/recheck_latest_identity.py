"""Recheck saved scene2 identity events without rerunning or changing tracking."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/scene2_0193_segment1_roi_v2_iou010'
OUT = RUN / 'identity_recheck_20261209'
OUT.mkdir(exist_ok=True)
p = json.loads((RUN / 'protocol.json').read_text())
gt = {}
for tr in ET.parse(ROOT / p['gt']).getroot().findall('track'):
    gid = int(tr.get('id'))
    for b in tr.findall('box'):
        if b.get('outside') == '1':
            continue
        f = int(b.get('frame'))
        if not 0 <= f < 1125:
            continue
        x1,y1,x2,y2 = [float(b.get(k)) for k in ('xtl','ytl','xbr','ybr')]
        gt[f,gid] = [(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,np.deg2rad(float(b.get('rotation','0')))]

def iou(a,b):
    aa = ((float(a[0]),float(a[1])),(float(a[2]),float(a[3])),float(np.rad2deg(a[4])))
    bb = ((float(b[0]),float(b[1])),(float(b[2]),float(b[3])),float(np.rad2deg(b[4])))
    _,pts = cv2.rotatedRectangleIntersection(aa,bb)
    inter = 0 if pts is None else abs(cv2.contourArea(pts))
    return inter / max(1e-9,a[2]*a[3]+b[2]*b[3]-inter)

names = ['A_nms','B_ios_conf','C_ios_area','E_short_recovery','F_full_recovery']
all_rows = []
for name in names:
    ev = pd.read_csv(RUN / f'{name}_mot_events.csv')
    matches = ev[ev.Type.isin(['MATCH','SWITCH'])]
    switches = ev[ev.Type == 'SWITCH']
    if switches.empty:
        continue
    records = {r['frame']:r for r in map(json.loads,(RUN / f'{name}.jsonl').open())}
    tracks = {}
    for f,r in records.items():
        for t in r['tracks']:
            tracks.setdefault(int(t[5]),{})[f] = t
    for sw in switches.itertuples():
        f,gid,new = int(sw.FrameId),int(sw.OId),int(sw.HId)
        prev = matches[(matches.OId==gid)&(matches.FrameId<f)].iloc[-1]
        last,old = int(prev.FrameId),int(prev.HId)
        gap = list(range(last+1,f))
        best = []
        for k in range(last,f+1):
            g = gt.get((k,gid))
            if g is None:
                continue
            ds = records[k]['detections']
            nearby = [(iou(g,d['xywhr']),d) for d in ds if np.linalg.norm(np.array(d['xywhr'][:2])-g[:2]) < 200]
            overlap,d = max(nearby,key=lambda x:x[0]) if nearby else (0,None)
            best.append(dict(frame=k,iou=overlap,conf=None if d is None else d['conf'],cls=None if d is None else d['cls']))
        gap_best = [b for b in best if b['frame'] in gap]
        old_before = max(k for k in tracks[old] if k<f)
        old_box = tracks[old][old_before]
        new_box = tracks[new][f]
        row = dict(group=name,gt=gid,frame=f,seconds=f/25,old_id=old,new_id=new,
                   previous_gt_match_frame=last,unmatched_frames=f-last-1,
                   gap_gt_absent_frames=sum((k,gid) not in gt for k in gap),
                   gap_gt_present_frames=len(gap_best),
                   old_last_output_before_switch=old_before,new_first_output=min(tracks[new]),
                   old_outputs_after_switch=sum(k>=f for k in tracks[old]),
                   old_last_conf=old_box[6],old_last_cls=old_box[7],new_conf=new_box[6],new_cls=new_box[7],
                   gap_no_detection_iou05=sum(b['iou']<.5 for b in gap_best),
                   gap_low_conf_detection=sum(b['iou']>=.5 and b['conf']<.7 for b in gap_best),
                   gap_high_conf_detection=sum(b['iou']>=.5 and b['conf']>=.7 for b in gap_best),
                   old_last_box=old_box[:5],new_box=new_box[:5],detection_timeline=best)
        all_rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k not in ['old_last_box','new_box','detection_timeline']}),flush=True)

(OUT/'switch_evidence.json').write_text(json.dumps(all_rows,indent=2),encoding='utf-8')
pd.DataFrame([{k:v for k,v in r.items() if k not in ['old_last_box','new_box','detection_timeline']} for r in all_rows]).to_csv(OUT/'switch_evidence.csv',index=False,encoding='utf-8-sig')
hash_check = {k:dict(expected=v,current=hashlib.sha256((ROOT/k).read_bytes()).hexdigest()) for k,v in p['source_hashes'].items()}
for v in hash_check.values():
    v['same'] = v['expected']==v['current']
(OUT/'source_check.json').write_text(json.dumps(hash_check,indent=2))
print('SOURCE_CHECK',json.dumps(hash_check),flush=True)
