"""Frozen-policy temporal holdout audit; never reselect from these results."""
import hashlib
import time
from pathlib import Path
import numpy as np
from evaluate_slicing_gt import torch, load_gt, match, GT
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save

OUT=Path('outputs/frozen_1600_temporal_validation_100')
SOURCE=Path('outputs/extended_1440_1600_full_pipeline_100')

def main():
    OUT.mkdir(exist_ok=True)
    src=read(SOURCE/'protocol.json');selected=read(SOURCE/'selected.json')
    assert selected['scheme']=='L1600_R25'
    used=set(src['frames']);sources=[]
    for folder in Path('outputs').iterdir():
        if not folder.is_dir() or folder==OUT:continue
        if not any(x in folder.name for x in ['slicing','slices_0037','reference','extended_1440']):continue
        for filename in ['protocol.json','samples.json']:
            path=folder/filename
            if not path.exists():continue
            data=read(path)
            if not isinstance(data,dict):continue
            added=[]
            for key in ['frames','calibration','validation','selection_frames']:
                vals=data.get(key,[])
                if isinstance(vals,list):added.extend(v for v in vals if isinstance(v,int))
            used.update(added)
            if added:sources.append(str(path))
    # Temporal gaps between the four selection blocks, with >=150-frame guard.
    intervals=[(450,820),(1410,2090),(2690,3370)]
    counts=[25,38,37];frames=[]
    for (lo,hi),count in zip(intervals,counts):
        pool=[f for f in range(lo,hi+1) if f not in used and min(abs(f-c) for c in src['frames'])>=150]
        assert len(pool)>=count
        frames.extend(pool[int(k)] for k in np.linspace(0,len(pool)-1,count))
    assert len(set(frames))==100 and not set(frames)&used
    schemes={name:src['schemes'][name] for name in ['L640_R25','L1280_R25','L1600_R25']}
    assert schemes['L1600_R25']==selected['windows']
    cfg=src['config']
    protocol={'frames':frames,'config':cfg,'schemes':schemes,'repeats':3,'frozen_selected':'L1600_R25',
              'gt':str(GT),'excluded_known_frames':sorted(used),'exclusion_sources':sources,
              'minimum_distance_to_selection_frames':min(abs(f-c) for f in frames for c in src['frames']),
              'selected_file_sha256':hashlib.sha256((SOURCE/'selected.json').read_bytes()).hexdigest(),
              'notes':['Temporal holdout within a previously used development video, not an independent scene or verified train-independent dataset.',
                       'Frames chosen without examining labels or predictions. Original selected policy and all inference/fusion settings frozen.',
                       'Two prespecified controls; results do not reselect or tune policy. P/R/F1 exact class-aware rotated IoU >=0.5.',
                       'Confidence 0.3 at input; no full mAP calculated. Three uncached repeats, rotating arm order.',
                       'Timing includes crop/preprocess/network/mapping/ROI/full fusion, excludes decoding/GT/saving.']}
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    save(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');e.warmup();gt=load_gt(set(frames),e.roi)
    assert all(gt[f] for f in frames)
    first=e.frame(frames[0]);e.detect(frames[0],first,schemes['L1600_R25'],cached=False)
    stats={name:[] for name in schemes}
    for i,f in enumerate(frames):
        frame=e.frame(f);names=list(schemes);names=names[i%3:]+names[:i%3]
        for name in names:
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
        save(OUT/'progress.json',{'done':i+1,'total':100});print(f'completed {i+1}/100 frame={f}',flush=True)
    rows=[]
    for name,entries in stats.items():
        tp=sum(sum(t[0] for t in x['tp']) for x in entries);n=sum(len(x['predictions']) for x in entries);ngt=sum(len(x['target_cls']) for x in entries)
        times=np.array([s for x in entries for s in x['seconds']]);p=tp/n;r=tp/ngt
        rows.append({'scheme':name,'P':p,'R':r,'F1':2*p*r/(p+r),'TP':tp,'FP':n-tp,'FN':ngt-tp,'gt_instances':ngt,'mean_ms':float(times.mean()*1000),'p95_ms':float(np.percentile(times,95)*1000),'fps':float(1/times.mean())})
    save(OUT/'summary.json',{'selected_unchanged':'L1600_R25','frames':frames,'rows':rows})
    lines=['# 固定1600＋25%方案：时间隔离验证','',
           '同一视频中另取100帧；不与已记录的既往实验采样帧重复，距本轮方案选择帧至少150帧。模型、ROI、batch8、FP32、输入640、conf0.3和完整后处理均固定。',
           '640＋25%和1280＋25%为事先指定的对照，不根据本次结果重新选择方案。',
           '|方案|P%|R%|F1%|TP|FP|FN|ms/原图|原图/s|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['scheme']}|{100*r['P']:.3f}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['TP']}|{r['FP']}|{r['FN']}|{r['mean_ms']:.2f}|{r['fps']:.2f}|")
    lines+=['','P/R/F1按同类旋转框IoU≥0.5计算，非mAP。每帧每组3次测速，不含解码、评估和保存。',
            '这属于同场景的时间隔离验证，视频此前用于开发，训练集来源重叠尚未核实，不能称为完全独立视频测试。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',rows,flush=True)

if __name__=='__main__':main()
