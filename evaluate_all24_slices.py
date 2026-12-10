"""Fresh full 24-arm calibration and validation; no prior candidate timing reuse."""
from pathlib import Path
import hashlib
import platform
import time
import numpy as np
from evaluate_slicing_gt import torch,load_gt,match
from mixed_slice.engine import Engine,sync
from mixed_slice.core import read,save,grid
from mixed_slice.roi import ROI
from scene_slice.policy import covered_scope
from scene_slice.soft_selection import soft_mass,utility
from audit_slicing_detection_errors import matrix

OUT=Path('outputs/all24_full_soft085_lambda04_20261204')

def main():
    cal=read('outputs/extended_1440_1600_full_pipeline_100/protocol.json')
    val=read('outputs/all21_temporal_validation_100/protocol.json')
    assert cal['config']==val['config'] and not set(cal['frames'])&set(val['frames'])
    cfg=cal['config'];roi=ROI(cfg['roi'],5120,2700)
    schemes={}
    for size in [640,800,960,1120,1280,1440,1600,1760]:
        for r in [.15,.2,.25]:
            schemes[f'L{size}_R{round(100*r)}']=[w for w in grid(5120,2700,size,r) if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    assert len(schemes)==24
    for name,windows in cal['schemes'].items():assert schemes[name]==windows
    assert all(covered_scope(ws,5120,2700,roi) for ws in schemes.values())
    protocol={'config':cfg,'schemes':schemes,'calibration_frames':cal['frames'],'validation_frames':val['frames'],'lambda':.4,'soft_iou_low':.5,'soft_iou_full':.85,'repeats':3,
              'notes':['All24 arms freshly measured on both splits. No previous candidate predictions or timing reused. Frozen shifted reference reused.',
                       'Fixed shifted reference built at IoU>0.8; soft match reaches full credit at0.85. No hard99%gate.',
                       'Known development video and previously examined validation set; exploratory extension, not fresh blind test.',
                       'Every crop resized to640 network input. No min_target_linear_scale gate applied in soft scoring.']}
    protocol['source_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,'mixed_slice/engine.py','mixed_slice/fusion.py','scene_slice/soft_selection.py','evaluate_slicing_gt.py']}
    protocol['environment']={'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'cpu_threads':4}
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    save(OUT/'protocol.json',protocol)
    print('windows',{n:len(w) for n,w in schemes.items()},flush=True)
    torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');e.warmup()
    gt=load_gt(set(cal['frames']+val['frames']),e.roi)
    first=e.frame(cal['frames'][0]);e.detect(cal['frames'][0],first,schemes['L1600_R20'],cached=False)
    results={}
    run_start=time.time()
    for split,frames in [('calibration',cal['frames']),('validation',val['frames'])]:
        stats={n:[] for n in schemes};soft={n:[] for n in schemes}
        for i,f in enumerate(frames):
            frame=e.frame(f);names=list(schemes);names=names[i%len(names):]+names[:i%len(names)]
            ref=read(Path('outputs/shifted_reference_trial_100/references')/f'{f:06d}.json')['reliable'] if split=='calibration' else None
            for name in names:
                path=OUT/split/'frames'/f'{f:06d}_{name}.json'
                if path.exists():entry=read(path)
                else:
                    times=[]
                    for _ in range(3):
                        sync();start=time.perf_counter();pred=sorted(e.detect(f,frame,schemes[name],cached=False),key=lambda d:-d['conf']);sync();times.append(time.perf_counter()-start)
                    entry={'frame':f,'seconds':times,'predictions':pred,'tp':match(pred,gt[f]).astype(int).tolist(),'target_cls':[d['cls'] for d in gt[f]]}
                    save(path,entry)
                stats[name].append(entry)
                if ref is not None:
                    pred=entry['predictions'];m=soft_mass(matrix(ref,pred),[d['cls'] for d in ref],[d['cls'] for d in pred],full=.85)
                    soft[name].append({'frame':f,'reference_count':len(ref),'candidate_count':len(pred),'soft_mass':m})
            save(OUT/'progress.json',{'split':split,'completed':i+1,'total_per_split':100,'total_arms':24,'elapsed_seconds':time.time()-run_start})
            print(split,i+1,'/100',f'elapsed={time.time()-run_start:.1f}s',flush=True)
        rows=[]
        for name,entries in stats.items():
            tp=sum(sum(t[0] for t in x['tp']) for x in entries);n=sum(len(x['predictions']) for x in entries);ng=sum(len(x['target_cls']) for x in entries)
            times=np.array([t for x in entries for t in x['seconds']]);p=tp/n;r=tp/ng
            row={'scheme':name,'windows':len(schemes[name]),'P':p,'R':r,'F1':2*p*r/(p+r),'TP':tp,'FP':n-tp,'FN':ng-tp,'gt_instances':ng,'mean_ms':float(1000*times.mean()),'fps':float(1/times.mean()),'p95_ms':float(1000*np.percentile(times,95))}
            if split=='calibration':
                records=soft[name];nr=sum(x['reference_count'] for x in records);nc=sum(x['candidate_count'] for x in records);m=sum(x['soft_mass'] for x in records)
                row.update(soft_F1_percent=200*m/(nr+nc),reference_count=nr,candidate_count=nc,soft_mass=m)
            rows.append(row)
        results[split]=rows;save(OUT/split/'summary.json',rows)
        if split=='calibration':
            save(OUT/'soft_per_frame.json',soft)
            combined={r['scheme']:dict(r,timing_source='current_full_run') for r in rows}
            tref=combined['L640_R25']['mean_ms']
            for r in combined.values():r['score']=utility(r['soft_F1_percent'],r['mean_ms'],tref,.4)
            ranking=sorted(combined.values(),key=lambda r:(-r['score'],r['mean_ms'],r['scheme']))
            selected=ranking[0]['scheme'];save(OUT/'calibration_ranking.json',ranking)
            save(OUT/'selected.json',{'scheme':selected,'windows':schemes[selected],'config':cfg,'rule':protocol,'selected_before_validation_run':True})
            print('CALIBRATION SELECTED',selected,flush=True)
    e.cap.release()
    save(OUT/'summary.json',dict(results,selected=selected,calibration_ranking=ranking))
    lines=['# 全部24组切片：统一标定与验证实验','',f'软匹配满分IoU=0.85，λ=0.4。标定选择：{selected}。',
           '同一模型、ROI、batch8、FP32、输入640和conf0.3、完整后处理。标定和验证各100帧，每组每帧3次实际推理。',
           '640、800、960、1120、1280、1440、1600、1760与15%、20%、25%全组合。全部24组本轮实测，不混用历史候选耗时。冻结参考沿用既有双网格结果。','',
           '|方案|软匹配F1%|标定ms|综合分数|','|---|---:|---:|---:|']
    for r in ranking:lines.append(f"|{r['scheme']}|{r['soft_F1_percent']:.4f}|{r['mean_ms']:.2f}|{r['score']:.4f}|")
    lines+=['','## 人工标注验证','', '|方案|切片数|P%|R%|F1%|FP|FN|ms/原图|原图/s|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results['validation']:lines.append(f"|{r['scheme']}|{r['windows']}|{100*r['P']:.3f}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['FP']}|{r['FN']}|{r['mean_ms']:.2f}|{r['fps']:.2f}|")
    lines+=['','P/R/F1按类别一致、旋转IoU≥0.5计算。无mAP计算；不含跟踪。耗时不含解码、评估和保存。',
            '验证帧已在此前查看，本次是候选扩展的探索性对比，不是全新盲测。参考构建阈值保持0.8。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('DONE',flush=True)

if __name__=='__main__':main()
