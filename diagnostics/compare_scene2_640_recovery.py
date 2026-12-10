"""Verify and compare requested640/15%, recoveryIoU0 run with same-cache IoU0.1 control."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/scene2_0193_segment1_roi_v2_iou010'
RUN=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou0'
CTRL=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou010_control'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

a,b,c=[read(r/'protocol.json') for r in [BASE,RUN,CTRL]]
for key in ['tracker','variants','detector','roi_sha256','gt_sha256','reid_sha256','exit_annotations_sha256','frames','start_frame','stop_frame_exclusive']:
    assert a[key]==b[key]==c[key],key
for name in b['policies']:
    old=dict(a['policies'][name]);new=dict(b['policies'][name]);control=dict(c['policies'][name])
    assert old.pop('min_recovery_iou')==control.pop('min_recovery_iou')==.1
    assert new.pop('min_recovery_iou')==0
    assert old==new==control
assert b['slice_size']==c['slice_size']==640 and b['overlap']==c['overlap']==.15
assert b['windows']==c['windows']
names=list(b['variants']);counts={}
for name in names:
    count=0
    with (RUN/f'{name}.jsonl').open() as f1,(CTRL/f'{name}.jsonl').open() as f2:
        for line1,line2 in zip(f1,f2):
            r1,r2=json.loads(line1),json.loads(line2)
            assert r1['frame']==r2['frame']==count
            assert r1['detections']==r2['detections']
            assert r1['audit']==r2['audit']
            count+=1
        assert not f1.read() and not f2.read()
    assert count==1125;counts[name]=count
assert all(x['cached'] for x in read(CTRL/'summary.json')['raw_timing'])
rows=[];gt77=[];bad={}
for label,root in [('1600/20%, IoU0.1',BASE),('640/15%, IoU0',RUN),('640/15%, IoU0.1',CTRL)]:
    summary=read(root/'summary.json')['results']
    for name in ['C_ios_area','E_short_recovery','F_full_recovery']:
        m=summary[name]
        row=dict(configuration=label,group=name,**{k:m[k] for k in ['mota','idf1','num_switches','num_transfers','num_false_positives','num_misses']})
        if name!='C_ios_area':
            audit=read(root/f'{name}_gt_audit.json')['recoveries']
            bad[label+' '+name]=[e for e in audit if e['gt_consistent'] is False]
            row.update(recoveries=len(audit),inconsistent_recoveries=len(bad[label+' '+name]))
        rows.append(row)
    ev=pd.read_csv(root/'F_full_recovery_mot_events.csv')
    hits=ev[(ev.OId==77)&ev.Type.isin(['MATCH','SWITCH'])]
    missing=ev[(ev.OId==77)&(ev.Type=='MISS')]
    gt77.append(dict(configuration=label,first_match=int(hits.FrameId.min()),matched_frames=len(hits),missed_frames=len(missing),
        track_ids=sorted(int(x) for x in hits.HId.unique()),frame963=hits[hits.FrameId==963][['FrameId','HId']].to_dict('records')))
save(RUN/'controlled_comparison.json',dict(parameter_check_passed=True,identical_detection_frames=counts,rows=rows,gt77=gt77,inconsistent_recoveries=bad))
lines=['# 0193新ROI：640＋15%与恢复IoU门槛对照','',
    '0–45秒，共1125帧。用户指定结果为640＋15%、恢复IoU门槛0；另以同一批检测缓存运行0.1对照。',
    '已核验模型、ROI、入口出口、GT、后处理、跟踪参数和恢复其他参数相同；所有组1125帧检测结果逐帧一致。',
    'IoU门槛设为0仅取消最小重叠过滤；既有geometry_weight=0.05评分项仍保持原设置。','',
    '|配置|组|MOTA %|IDF1 %|IDSW|TRANSFER|FP|FN|恢复数|跨GT恢复数|',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['configuration']}|{r['group']}|{100*r['mota']:.3f}|{100*r['idf1']:.3f}|{int(r['num_switches'])}|{int(r['num_transfers'])}|{int(r['num_false_positives'])}|{int(r['num_misses'])}|{r.get('recoveries','—')}|{r.get('inconsistent_recoveries','—')}|")
lines+=['','GT77（长期恢复组）：']
for r in gt77:lines.append(f"- {r['configuration']}：首次匹配第{r['first_match']}帧，匹配{r['matched_frames']}帧，漏跟踪{r['missed_frames']}帧；预测ID {r['track_ids']}。")
lines+=['','跨真实车辆的恢复事件（按人工GT前后对应审计）：']
for label,events in bad.items():
    for e in events:lines.append(f"- {label}，帧{e['frame']}，ID{e['id']}：GT{e['previous_gt']}→GT{e['next_gt']}，相似度{e['similarity']:.4f}，IoU={e['iou']:.6f}。")
(RUN/'CONTROLLED_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(rows=rows,gt77=gt77,inconsistent_recoveries=bad),ensure_ascii=False),flush=True)
