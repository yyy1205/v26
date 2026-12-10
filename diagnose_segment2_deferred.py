"""Attribute observed misses to frozen birth-gating decisions; do not retune."""
import json
from collections import Counter
from pathlib import Path
import cv2,numpy as np,pandas as pd
from run_fragment_ablation_30s import load_gt,ious,poly,save
from mixed_slice.roi import ROI
root=Path('outputs/segment2_30_60_ablation')
p=json.loads((root/'protocol.json').read_text());cfg=p['detector']
roi=ROI(cfg['roi'],5120,2700);gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
audit=json.loads((root/'F_full_recovery_gt_audit.json').read_text())
counts=Counter(e['gt'] for e in audit['deferred_occurrences'])
records={name:{r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())} for name in ['C_ios_area','F_full_recovery']}
events={name:pd.read_csv(root/f'{name}_mot_events.csv') for name in records}
diagnosis=[]
for gid in audit['deferred_unique_gt']:
    frames=[e['frame'] for e in audit['deferred_occurrences'] if e['gt']==gid]
    row=dict(gt=gid,deferred_occurrences=counts[gid],first_deferred=min(frames),last_deferred=max(frames))
    for name,ev in events.items():
        sub=ev[(ev.OId==gid)&ev.Type.isin(['MATCH','SWITCH','MISS'])]
        row[name]=dict(matches=int(sub.Type.isin(['MATCH','SWITCH']).sum()),misses=int((sub.Type=='MISS').sum()))
    initial=[]
    for f in range(900,910):
        g=next((g for g in gt[f] if g['id']==gid),None)
        if not g:continue
        ds=records['C_ios_area'][f]['detections'];sim=ious([g['xywhr']],[d['xywhr'] for d in ds])[0]
        idx=int(sim.argmax()) if len(sim) else None
        initial.append(dict(frame=f,gt_box=g['xywhr'],best_iou=None if idx is None else float(sim[idx]),
            confidence=None if idx is None else ds[idx]['conf']))
    row['initial_detections']=initial;diagnosis.append(row)
save(root/'deferred_diagnosis.json',diagnosis)
cap=cv2.VideoCapture(p['video']);panels=[]
for f in [900,904,906,1200,1500,1798]:
    g=next(g for g in gt[f] if g['id']==43);cx,cy=g['xywhr'][:2]
    ox,oy=max(0,int(cx)-170),max(0,int(cy)-110)
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    crop=img[oy:oy+220,ox:ox+340].copy()
    cv2.polylines(crop,[np.int32(poly(g['xywhr'])-[ox,oy])],True,(0,255,0),2)
    labels=[]
    for name,color in [('C_ios_area',(255,180,0)),('F_full_recovery',(0,0,255))]:
        tracks=records[name][f]['tracks'];sim=ious([g['xywhr']],[t[:5] for t in tracks])[0]
        matched=[tracks[i] for i in np.where(sim>=.5)[0]]
        for t in matched:cv2.polylines(crop,[np.int32(poly(t[:5])-[ox,oy])],True,color,1)
        labels.append(f'{name[0]}: '+(','.join(str(int(t[5])) for t in matched) if matched else 'NO TRACK'))
    canvas=np.zeros((500,680,3),np.uint8);canvas[60:]=cv2.resize(crop,(680,440))
    cv2.putText(canvas,f'GT43 / frame {f} / {f/p["fps"]:.2f}s',(10,23),0,.6,(255,255,255),1)
    cv2.putText(canvas,'; '.join(labels)+' | GT green; C cyan; F red',(10,46),0,.45,(255,255,255),1)
    panels.append(canvas)
cap.release()
cv2.imwrite(str(root/'event_review/gt43_deferred.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,6,2)]))
report=root/'REPORT.md'
marker='\n## 结果解释与主要失败案例\n'
body=report.read_text(encoding='utf-8').split(marker)[0]
body+=marker+'\n'
body+='面积优选相对NMS将Frag从25降至16，FP从224降至220，FN从442降至432；与第一段方向一致。仅IOS＋置信度优选降低了检测FP，但跟踪指标没有变化。截断评分过滤减少10个跟踪FP，却增加74个FN，当前参数下总体负收益。\n\n'
body+='短期恢复在第1058帧（35.302秒）正确恢复GT0，IDSW从1降至0。但GT43在起始5帧内因检测高低置信度交替，未形成确认轨迹，随后内部新建ID限制持续阻止建轨。C对该车匹配892帧、漏7帧；F匹配0帧、漏899帧。该车多出的892个FN基本解释恢复组净增加891个FN，不能把IDSW下降单独解释为整体改善。详见[GT43逐帧对比](event_review/gt43_deferred.jpg)及deferred_diagnosis.json。\n\n'
body+='E与F指标完全一致；F归档21个身份，但没有from_dormant恢复事件，本片段未验证长期池收益。所有组均有1次TRANSFER，因此恢复组IDSW为0也不代表全片段没有身份问题。\n\n'
body+='后续修改方向应优先考虑启动阶段未确认目标的延续、内部候选的临时轨迹及有限等待后的建轨兜底；普通IoU关联和ReID使用阶段仍保持不变。本次没有修改参数或追加实验。\n'
report.write_text(body,encoding='utf-8')
print(json.dumps(diagnosis,indent=2))
