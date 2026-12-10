# -*- coding: utf-8 -*-
"""Verify 800/15 tracking against the frozen 640/15 baseline and export comparison."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/scene2_0193_segment1_roi_v2_640r15_iou0'
NEW=ROOT/'outputs/scene2_0193_segment1_roi_v2_800r15_iou0'
def read(p):return json.loads(p.read_text(encoding='utf8'))
a,b=read(OLD/'protocol.json'),read(NEW/'protocol.json')
for key in ['tracker','variants','detector','policies','roi_sha256','gt_sha256','reid_sha256','exit_annotations_sha256','frames','start_frame','stop_frame_exclusive','source_hashes']:
    assert a[key]==b[key],key
assert b['slice_size']==800 and b['overlap']==.15 and len(b['windows'])==17
assert all(p['min_recovery_iou']==0 for p in b['policies'].values())
assert read(NEW/'progress.json')['completed']
rows=[];gt77=[]
for label,folder in [('640+15%',OLD),('800+15%',NEW)]:
    s=read(folder/'summary.json');assert s['frames']==1125
    for name,m in s['results'].items():
        count=0
        for i,line in enumerate((folder/f'{name}.jsonl').open()):
            assert json.loads(line)['frame']==i;count+=1
        assert count==1125
        row=dict(configuration=label,group=name,**{k:m[k] for k in ['mota','idf1','num_switches','num_transfers','num_fragmentations','num_false_positives','num_misses']})
        if name.startswith(('E_','F_')):
            audit=read(folder/f'{name}_gt_audit.json')['recoveries']
            row.update(recoveries=len(audit),inconsistent_recoveries=sum(e['gt_consistent'] is False for e in audit))
        rows.append(row)
    ev=pd.read_csv(folder/'F_full_recovery_mot_events.csv')
    hit=ev[(ev.OId==77)&ev.Type.isin(['MATCH','SWITCH'])];miss=ev[(ev.OId==77)&(ev.Type=='MISS')]
    gt77.append(dict(configuration=label,first_match=int(hit.FrameId.min()) if len(hit) else None,matched_frames=len(hit),missed_frames=len(miss),track_ids=sorted(int(v) for v in hit.HId.unique())))
lines=['# 0193新ROI：800＋15% 跟踪消融与640＋15%对照','',
       '视频0–45秒，1125帧；batch=8，排除与ROI无交集的切片。640为20片，800为17片。恢复IoU门槛均为0；其他配置、GT及源代码哈希均核验一致。',
       'A=NMS；B=IOS按置信度；C=IOS按面积；E=C＋短期恢复；F=E＋长期休眠池。沿用前次设置，不运行D截断组。','',
       '|配置|组别|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|恢复次数|跨GT恢复|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"|{r['configuration']}|{r['group']}|{r['mota']*100:.4f}|{r['idf1']*100:.4f}|{int(r['num_switches'])}|{int(r['num_transfers'])}|{int(r['num_fragmentations'])}|{int(r['num_false_positives'])}|{int(r['num_misses'])}|{r.get('recoveries','—')}|{r.get('inconsistent_recoveries','—')}|")
lines+=['','GT77（长期恢复组）：']
for r in gt77:lines.append(f"- {r['configuration']}：首匹配帧{r['first_match']}，匹配{r['matched_frames']}帧，漏跟踪{r['missed_frames']}帧，轨迹ID {r['track_ids']}。")
lines+=['','FP、FN为跟踪输出相对人工GT的逐帧实例数，不是前述切片检测验证集上的FP、FN。时间范围为0–45秒，不代表全视频。恢复前后GT一致性为事后诊断，不参与跟踪。']
(NEW/'COMPARISON_640_800.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(NEW/'comparison_640_800.json').write_text(json.dumps(dict(protocol_checks_passed=True,rows=rows,gt77=gt77),ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(rows=rows,gt77=gt77),ensure_ascii=False))
