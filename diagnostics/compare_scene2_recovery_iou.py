# -*- coding: utf-8 -*-
"""Verify same-detection recovery IoU comparisons for both slicing configurations."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf8'))
rows=[];checks={}
for size in [640,800]:
    base=ROOT/f'outputs/scene2_0193_segment1_roi_v2_{size}r15_iou0'
    ctrl=ROOT/f'outputs/scene2_0193_segment1_roi_v2_{size}r15_iou010_control'
    a,b=read(base/'protocol.json'),read(ctrl/'protocol.json')
    for key in ['tracker','variants','detector','windows','roi_sha256','gt_sha256','reid_sha256','exit_annotations_sha256','frames','start_frame','stop_frame_exclusive','source_hashes']:
        assert a[key]==b[key],(size,key)
    for name in a['policies']:
        x,y=dict(a['policies'][name]),dict(b['policies'][name])
        assert x.pop('min_recovery_iou')==0 and y.pop('min_recovery_iou')==.1
        assert x==y
    sa,sb=read(base/'summary.json'),read(ctrl/'summary.json')
    assert sa['frames']==sb['frames']==1125
    assert all(r['cached'] for r in sb['raw_timing'])
    for name in a['variants']:
        count=0
        with (base/f'{name}.jsonl').open() as f1,(ctrl/f'{name}.jsonl').open() as f2:
            for i,(l1,l2) in enumerate(zip(f1,f2)):
                r1,r2=json.loads(l1),json.loads(l2)
                assert r1['frame']==r2['frame']==i
                assert r1['detections']==r2['detections'] and r1['audit']==r2['audit']
                count+=1
            assert not f1.read() and not f2.read()
        assert count==1125
        if name.startswith(('A_','B_','C_')):
            for k in ['mota','idf1','num_switches','num_transfers','num_false_positives','num_misses','num_fragmentations']:
                assert sa['results'][name][k]==sb['results'][name][k],(size,name,k)
        else:
            events=read(ctrl/f'{name}_recovery_events.json')
            assert all(e['iou']>=.1 for e in events if e['type']=='recovered')
            for gate,folder,s in [(0,base,sa),(.1,ctrl,sb)]:
                m=s['results'][name];audit=read(folder/f'{name}_gt_audit.json')['recoveries']
                rows.append(dict(slice_size=size,iou=gate,group=name,**{k:m[k] for k in ['mota','idf1','num_switches','num_transfers','num_false_positives','num_misses']},recoveries=len(audit),cross_gt_recoveries=sum(e['gt_consistent'] is False for e in audit),recovery_audit=audit))
    checks[str(size)]=dict(same_detections_all_5_groups=True,frames=1125,non_recovery_groups_unchanged=True,protocol_only_iou_changed=True)
OUT=ROOT/'outputs/scene2_0193_segment1_roi_v2_800r15_iou010_control'
lines=['# 640 / 800 切片：恢复IoU 0与0.1的同检测对照','',
       '0193新ROI，0–45秒；只改变恢复ProbIoU门槛。已核验各组1125帧检测结果完全一致，普通跟踪A/B/C指标不变。跨GT恢复表示恢复前后GT不同，仍需排查GT断号。','',
       '|切片|恢复IoU|组别|MOTA %|IDF1 %|IDSW|TRANSFER|FP|FN|恢复次数|跨GT恢复|',
       '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['slice_size']}＋15%|{r['iou']}|{r['group']}|{r['mota']*100:.4f}|{r['idf1']*100:.4f}|{int(r['num_switches'])}|{r['num_transfers']}|{int(r['num_false_positives'])}|{int(r['num_misses'])}|{r['recoveries']}|{r['cross_gt_recoveries']}|")
(OUT/'IOU_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(OUT/'iou_comparison.json').write_text(json.dumps(dict(checks=checks,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(checks=checks,rows=[{k:v for k,v in r.items() if k!='recovery_audit'} for r in rows]),ensure_ascii=False))
