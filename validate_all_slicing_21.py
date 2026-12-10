"""All 21 frozen candidates on the existing temporal holdout, without reselection."""
import hashlib
import time
from pathlib import Path
import numpy as np
from evaluate_slicing_gt import torch, load_gt, match
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save

OUT=Path('outputs/all21_temporal_validation_100')

def main():
    base=read('outputs/frozen_1600_temporal_validation_100/protocol.json')
    old=read('outputs/full_pipeline_ratio_grid_conf03_100/protocol.json')
    extra=read('outputs/extended_1440_1600_full_pipeline_100/protocol.json')
    assert base['config']==old['config']==extra['config']
    schemes=dict(old['schemes']);schemes.update(extra['schemes']);assert len(schemes)==21
    schemes=dict(sorted(schemes.items(),key=lambda x:tuple(map(int,x[0].replace('L','').replace('R','').split('_')))))
    frames=base['frames'];cfg=base['config']
    assert not set(frames)&set(extra['frames'])
    protocol=dict(base,schemes=schemes,notes=base['notes']+[
        'All 21 candidates evaluated; original frozen selection remains L1600_R25. No new selection from validation.',
        'All arms including the three earlier controls remeasured in this run for timing comparability.',
        'Three uncached repeats per frame/arm, rotating arm order. Existing completed files resumed only with identical protocol.'])
    protocol['source_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,'mixed_slice/engine.py','mixed_slice/fusion.py','evaluate_slicing_gt.py']}
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    save(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');e.warmup();gt=load_gt(set(frames),e.roi)
    assert all(gt[f] for f in frames)
    first=e.frame(frames[0]);e.detect(frames[0],first,schemes['L1600_R25'],cached=False)
    stats={s:[] for s in schemes}
    started=time.time()
    for i,f in enumerate(frames):
        frame=e.frame(f);names=list(schemes);names=names[i%21:]+names[:i%21]
        for j,name in enumerate(names):
            path=OUT/'frames'/f'{f:06d}_{name}.json'
            if path.exists():entry=read(path)
            else:
                times=[]
                for _ in range(3):
                    sync();start=time.perf_counter();pred=sorted(e.detect(f,frame,schemes[name],cached=False),key=lambda d:-d['conf']);sync();times.append(time.perf_counter()-start)
                tp=match(pred,gt[f])
                entry={'frame':f,'seconds':times,'predictions':pred,'tp':tp.astype(int).tolist(),'target_cls':[d['cls'] for d in gt[f]]}
                save(path,entry)
            stats[name].append(entry)
            save(OUT/'progress.json',{'completed_frames':i,'frame':f,'arm':name,'completed_arms_in_frame':j+1,'total_frames':100,'total_arms':21,'elapsed_seconds':time.time()-started})
        print(f'completed {i+1}/100 frame={f} elapsed={time.time()-started:.1f}s',flush=True)
    rows=[]
    for name,entries in stats.items():
        assert len(entries)==100 and all(len(x['seconds'])==3 for x in entries)
        tp=sum(sum(t[0] for t in x['tp']) for x in entries);n=sum(len(x['predictions']) for x in entries);ngt=sum(len(x['target_cls']) for x in entries)
        times=np.array([s for x in entries for s in x['seconds']]);p=tp/max(n,1);r=tp/ngt
        rows.append({'scheme':name,'windows':len(schemes[name]),'P':p,'R':r,'F1':2*p*r/(p+r),'TP':tp,'FP':n-tp,'FN':ngt-tp,'gt_instances':ngt,'mean_ms':float(times.mean()*1000),'p95_ms':float(np.percentile(times,95)*1000),'fps':float(1/times.mean())})
    save(OUT/'summary.json',{'selected_unchanged':'L1600_R25','frames':frames,'rows':rows})
    lines=['# 全部21组切片方案：同场景时间隔离验证','',
           '固定同一100帧，与标定帧无重复，距离最近标定帧至少153帧。原选择1600＋25%不变，不依据验证集重新选型。',
           '统一最终轻量化剪枝微调模型、ROI、batch8、FP32、网络输入640、输入conf0.3及完整后处理。所有21组本轮重新测速，每组每帧3次，轮换顺序。',
           '|方案|切片数|P%|R%|F1%|TP|FP|FN|ms/原图|原图/s|P95 ms|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['scheme']}|{r['windows']}|{100*r['P']:.3f}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['TP']}|{r['FP']}|{r['FN']}|{r['mean_ms']:.2f}|{r['fps']:.2f}|{r['p95_ms']:.2f}|")
    lines+=['','P/R/F1采用同类一对一旋转框IoU≥0.5匹配；不报告置信度截断条件下的完整mAP。',
            '耗时含切片、预处理、推理、坐标映射、ROI及完整后处理，不含视频解码、GT匹配和保存。',
            '验证属于同一开发视频中的时间隔离帧，不代表跨视频泛化，训练数据来源重叠尚未核实。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    e.cap.release();print('DONE',flush=True)

if __name__=='__main__':main()
