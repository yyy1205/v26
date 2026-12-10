# -*- coding: utf-8 -*-
import json,sys
from pathlib import Path
import pandas as pd
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI
P=ROOT/'outputs/scene2_0193_segment1_roi_v2_800r15_iou0'
protocol=json.loads((P/'protocol.json').read_text(encoding='utf8'))
w,h=protocol['video_size'];gt=load_gt(1125,ROI(protocol['detector']['roi'],w,h),protocol['gt'])
out={}
for name in protocol['variants']:
    d=pd.read_csv(P/f'{name}_mot_events.csv');matches=d[d.Type.isin(['MATCH','SWITCH'])]
    path=P/f'{name}_gt_audit.json';audit=json.loads(path.read_text())['recoveries'] if path.exists() else []
    rows=[]
    for e in d[d.Type=='TRANSFER'].itertuples():
        before=matches[(matches.HId==e.HId)&(matches.FrameId<e.FrameId)];prior=before.iloc[-1]
        rec=[a for a in audit if a['id']==e.HId and prior.FrameId<a['frame']<=e.FrameId]
        old,current=int(prior.OId),int(e.OId);fr=int(e.FrameId)
        gids={g['id'] for g in gt[fr]}
        rows.append(dict(frame=fr,seconds=fr/25,gt=current,id=int(e.HId),prior_frame=int(prior.FrameId),prior_gt=old,both_gt_present=old in gids and current in gids,recovery=rec))
    out[name]=rows
(P/'transfer_investigation.json').write_text(json.dumps(out,indent=2),encoding='utf8')
lines=['# 800＋15% TRANSFER 核查','',
       'TRANSFER 表示同一预测轨迹ID前后匹配到不同GT。以下为motmetrics事件及恢复日志的逐项对应；帧号从0开始。','',
       '|组别|TRANSFER帧／秒|预测ID|前GT→后GT|前匹配帧|恢复帧|恢复相似度|恢复IoU|当帧两GT均在ROI|',
       '|---|---|---:|---|---:|---:|---:|---:|---|']
for name,rows in out.items():
    for e in rows:
        r=e['recovery'][-1] if e['recovery'] else None
        lines.append(f"|{name}|{e['frame']}／{e['seconds']:.2f}|{e['id']}|{e['prior_gt']}→{e['gt']}|{e['prior_frame']}|{r['frame'] if r else '无'}|{r['similarity'] if r else '—'}|{r['iou'] if r else '—'}|{e['both_gt_present']}|")
lines+=['','A/B/C均有同一时刻的基线事件；E/F中的其他事件需结合恢复日志区分。事件数不能跨组相加为独立事故数。']
(P/'TRANSFER_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
review=P/'transfer_review';review.mkdir(exist_ok=True)
name='F_full_recovery';records={r['frame']:r for r in map(json.loads,(P/f'{name}.jsonl').open())}
cap=cv2.VideoCapture(protocol['video']);images=[]
for event in out[name]:
    frames=[event['prior_frame'],event['recovery'][0]['frame'] if event['recovery'] else event['frame'],event['frame']]
    panels=[];identities=[event['prior_gt'],event['gt']]
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read();assert ok
        targets=[g for g in gt[f] if g['id'] in identities]
        tracked=[t for t in records[f]['tracks'] if int(t[5])==event['id']]
        primary=next((g for g in targets if g['id']==(event['prior_gt'] if f==frames[0] else event['gt'])),targets[0] if targets else None)
        center=np.array(primary['xywhr'][:2] if primary else tracked[0][:2]);side=460
        lo=np.maximum(0,np.minimum([w-side,h-side],(center-side/2).astype(int)))
        crop=image[lo[1]:lo[1]+side,lo[0]:lo[0]+side].copy()
        for g in targets:cv2.polylines(crop,[np.int32(poly(g['xywhr'])-lo)],True,(0,255,0),2)
        for t in tracked:cv2.polylines(crop,[np.int32(poly(t[:5])-lo)],True,(0,60,255),2)
        panel=np.full((590,480,3),24,np.uint8);panel[120:580,10:470]=crop
        labels=[f'frame {f} / {f/25:.2f}s',f'Prediction ID {event["id"]} (red)',f'GT {event["prior_gt"]} -> {event["gt"]}', 'Visible GT: '+','.join(str(g['id']) for g in targets)]
        for k,label in enumerate(labels):cv2.putText(panel,label,(10,24+k*28),0,.55,(240,240,240),1,cv2.LINE_AA)
        panels.append(panel)
    filename=f'F_TRANSFER_f{event["frame"]}.jpg';cv2.imwrite(str(review/filename),np.hstack(panels));images.append(filename)
cap.release()
(review/'index.html').write_text('<meta charset="utf-8"><h1>TRANSFER: previous / recovery / transfer</h1>'+''.join(f'<p>{x}</p><a href="{x}"><img style="max-width:100%" src="{x}"></a>' for x in images),encoding='utf8')
print(json.dumps(out,indent=2))
