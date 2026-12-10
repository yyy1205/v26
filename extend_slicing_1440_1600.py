"""Select a slicing policy with identical full fusion, conf0.3 and ROI for every arm."""
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
from evaluate_slicing_gt import torch, load_gt, match
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save, grid
from scene_slice.policy import metrics, choose
from compare_candidates_full_reference import report


def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--out',default='outputs/extended_1440_1600_full_pipeline_100');args=p.parse_args()
    source=read('outputs/slicing_ratio_grid_100_roi/protocol.json');cfg=source['config'];cfg['inference']['confidence']=.3
    frames=source['frames'][:args.limit] if args.limit else source['frames'];schemes={k:source['schemes'][k] for k in ['L640_R25','L1280_R25']};repeats=1 if args.limit else 3
    from mixed_slice.roi import ROI
    roi=ROI(cfg['roi'],5120,2700)
    for size in [1440,1600]:
        for ratio in [.15,.20,.25]:
            schemes[f'L{size}_R{round(ratio*100)}']=[w for w in grid(5120,2700,size,ratio) if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    constraints=read('scene_slices_config.json')['constraints'];constraints['min_target_linear_scale']=.4;out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    protocol={'frames':frames,'schemes':schemes,'config':cfg,'constraints':constraints,'repeats':repeats,'reference':'frozen_shifted_consensus_640',
              'source_sha256':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['mixed_slice/fusion.py','mixed_slice/engine.py','scene_slice/policy.py',__file__]},
              'notes':['All arms use conf0.3 at model input, full original fusion and identical ROI.','Reference consistency and measured latency only determine selection; human GT P/R are diagnostic only.',
                       'These 100 development frames are used for selection, not independent validation. No full mAP reported from confidence-truncated predictions.',
                       'Three uncached timing repeats per frame; rotating scheme order; timing excludes decode, GT and reference matching, and saving.','Six new combinations plus two contemporaneous controls. Fixed shifted consensus reference reused. Size cap expanded to 1600 by user request, other gates unchanged.']}
    if (out/'protocol.json').exists() and read(out/'protocol.json')!=protocol:raise ValueError('Protocol mismatch')
    save(out/'protocol.json',protocol);torch.set_num_threads(4);e=Engine(cfg,out/'engine');e.warmup();gt=load_gt(set(frames),e.roi)
    # Warm the full postprocessor too; its first imports are not charged to a candidate.
    first=e.frame(frames[0]);e.fuse(e.raw(frames[0],first,schemes['L640_R25'],cached=False))
    stats={name:[] for name in schemes};comparisons={name:[] for name in schemes}
    for order,index in enumerate(frames):
        image=e.frame(index);names=list(schemes);names=names[order%len(names):]+names[:order%len(names)];current={}
        for name in names:
            path=out/'frames'/f'{index:06d}_{name}.json'
            if path.exists():entry=read(path)
            else:
                times=[];posts=[]
                for _ in range(repeats):
                    sync();start=time.perf_counter();raw=e.raw(index,image,schemes[name],cached=False);sync();post_start=time.perf_counter()
                    pred=sorted(e.fuse(raw),key=lambda d:-d['conf']);sync();end=time.perf_counter();times.append(end-start);posts.append(end-post_start)
                tp=match(pred,gt[index])
                entry={'frame':index,'seconds':times,'post_seconds':posts,'raw_count':len(raw),'predictions':pred,'tp':tp.astype(int).tolist(),'target_cls':[d['cls'] for d in gt[index]]}
                save(path,entry)
            current[name]=entry;stats[name].append(entry)
        reference=read(Path('outputs/shifted_reference_trial_100/references')/f'{index:06d}.json')['reliable']
        for name in schemes:
            r=report(reference,current[name]['predictions'],constraints);r['frame']=index;comparisons[name].append(r)
        save(out/'progress.json',{'done':order+1,'total':len(frames),'candidates':len(schemes)});print(f'completed {order+1}/{len(frames)} frame={index}',flush=True)
    rows=[]
    for name,entries in stats.items():
        times=np.array([v for x in entries for v in x['seconds']]);posts=np.array([v for x in entries for v in x['post_seconds']])
        tp=sum(sum(v[0] for v in x['tp']) for x in entries);pred=sum(len(x['predictions']) for x in entries);ngt=sum(len(x['target_cls']) for x in entries)
        rows.append({'id':'reference' if name=='L640_R25' else name,'scheme':name,'windows':len(schemes[name]),'metrics':metrics(comparisons[name],constraints),
                     'mean_seconds':float(times.mean()),'post_ms':float(posts.mean()*1000),'p95_ms':float(np.percentile(times,95)*1000),
                     'human_P':tp/max(1,pred),'human_R':tp/max(1,ngt),'human_tp':tp,'human_fp':pred-tp,'human_fn':ngt-tp})
    selected,reason=choose(rows);ref=next(r for r in rows if r['id']=='reference');best=next(r for r in rows if r['id']==selected)
    save(out/'summary.json',{'selected':best['scheme'],'reason':reason,'rows':rows,'speedup':ref['mean_seconds']/best['mean_seconds'],
                          'latency_reduction_pct':100*(1-best['mean_seconds']/ref['mean_seconds'])})
    save(out/'selected.json',{'frozen':True,'scheme':best['scheme'],'windows':schemes[best['scheme']],'config':cfg,'constraints':constraints,'selection_frames':frames,'independent_validation_completed':False})
    save(out/'reference_comparison_per_frame.json',comparisons)
    lines=['# 相同完整后处理与输入置信度下的15组自适应切分选择','',f'共{len(frames)}帧；输入conf=0.3、batch8、FP32、网络输入640、相同ROI、最终轻量化剪枝微调模型；每组每帧重复测速{repeats}次。',
           '所有组启用短边20像素过滤、截断感知、碎片拼接/拒绝、同类别IoS-NMM、旋转NMS和跨类别IoS-NMM。',
           '选择条件：同类一对一旋转IoU>0.8，参考恢复率≥99%，匹配IoU中位数和P10≥0.8。达标后选完整检测耗时最小且快于参考的方案。',
           f"选择结果：{best['scheme']}；原因：{reason}；相对参考加速{ref['mean_seconds']/best['mean_seconds']:.3f}倍。",'',
           '|方案|切片数|参考恢复率 %|IoU中位数|IoU P10|达标|检测ms/原图|后处理ms|原图/s|真实P %|真实R %|',
           '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['metrics'];lines.append(f"|{r['scheme']}|{r['windows']}|{100*m['reference_recovery']:.3f}|{m['matched_iou_median']:.4f}|{m['matched_iou_p10']:.4f}|{m['passes']}|{1000*r['mean_seconds']:.2f}|{r['post_ms']:.2f}|{1/r['mean_seconds']:.2f}|{100*r['human_P']:.3f}|{100*r['human_R']:.3f}|")
    lines+=['','参考为本轮重测的640+25%，自身恢复率应为100%。人工标注P/R仅用于审计，没有参与选择；本轮输入置信度0.3，不报告与之前低置信度评估混用的mAP。',
            '耗时含裁剪、模型调用、坐标映射、ROI过滤与完整后处理，不含解码、标注/参考匹配和保存。当前100帧为已使用的开发数据；所选方案还需独立帧验证。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',flush=True)


if __name__=='__main__':main()
