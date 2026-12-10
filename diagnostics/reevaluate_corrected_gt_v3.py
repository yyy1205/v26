# -*- coding: utf-8 -*-
"""Reevaluate saved tracks with user-corrected identities, without retracking."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import motmetrics as mm
from run_fragment_ablation_30s import load_gt,ious
from mixed_slice.roi import ROI
OUT=ROOT/'outputs/scene2_0193_gt_corrected_v3';GT=OUT/'mota02_corrected_v3.xml'
runs={f'{size}_iou{gate}':ROOT/f'outputs/scene2_0193_segment1_roi_v2_{size}r15_{suffix}' for size in [640,800] for gate,suffix in [(0,'iou0'),(.1,'iou010_control')]}
all_results={};mh=mm.metrics.create()
for label,path in runs.items():
    p=json.loads((path/'protocol.json').read_text(encoding='utf8'));w,h=p['video_size']
    roi=ROI(p['detector']['roi'],w,h);gt=load_gt(p['stop_frame_exclusive'],roi,GT)
    original=json.loads((path/'summary.json').read_text(encoding='utf8'))['results'];results={}
    folder=OUT/'evaluation'/label;folder.mkdir(parents=True,exist_ok=True)
    for name in p['variants']:
        acc=mm.MOTAccumulator(auto_id=False);count=0
        with (path/f'{name}.jsonl').open() as source:
            for line in source:
                r=json.loads(line);f=r['frame'];assert f==p['start_frame']+count
                targets=gt[f];tracks=r['tracks'];sim=ious([g['xywhr'] for g in targets],[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
                acc.update([g['id'] for g in targets],[int(t[5]) for t in tracks],dist,frameid=f);count+=1
        assert count==1125
        m=mh.compute(acc,metrics=['mota','idf1','precision','recall','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
        m['num_transfers']=int((acc.events.Type=='TRANSFER').sum())
        # Identity merge cannot change presence or geometrical matching counts here.
        for k in ['num_false_positives','num_misses']:assert m[k]==original[name][k],(label,name,k)
        acc.events.to_csv(folder/f'{name}_mot_events.csv')
        m['previous_metrics']={k:original[name][k] for k in m};results[name]=m
        print(label,name,json.dumps({k:v for k,v in m.items() if k!='previous_metrics'}),flush=True)
    all_results[label]=dict(source_run=str(path),frames=count,results=results)
payload=dict(gt=str(GT),gt_sha256=hashlib.sha256(GT.read_bytes()).hexdigest(),identity_merge={'686':157},reused_saved_tracks=True,runs=all_results)
(OUT/'tracking_evaluation_v3.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
lines=['# 修正GT后的跟踪评估','', '将GT686统一为GT157。0193新ROI，0–45秒、1125帧。复用原跟踪输出，不重新检测或跟踪。其余标注与框坐标不变。','',
       '|切片|恢复IoU|组别|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|',
       '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for label,data in all_results.items():
    size,gate=label.split('_iou')
    for name,m in data['results'].items():lines.append(f"|{size}＋15%|{gate}|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
lines+=['','原始实验文件未覆盖；上表为修正GT后的重新评估。FN、FP为跟踪逐帧实例统计。']
(OUT/'TRACKING_EVALUATION_V3.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('DONE',flush=True)
