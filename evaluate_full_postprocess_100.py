"""Paired ROI evaluation of legacy full fusion versus ordinary rotated NMS."""
import argparse
import time
import hashlib
from pathlib import Path
import numpy as np
from evaluate_slicing_gt import load_gt, match, nms, torch, ap_per_class
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save

SOURCE=Path('outputs/slicing_ratio_grid_100_roi')


def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--out',default='outputs/slicing_640_r25_full_postprocess_100');args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    original=read(SOURCE/'protocol.json');cfg=original['config']
    indices=original['frames'][:args.limit] if args.limit else original['frames']
    windows=original['schemes']['L640_R25'];repeats=1 if args.limit else 3
    protocol={'source':str(SOURCE),'frames':indices,'windows':windows,'config':cfg,'repeats':repeats,
              'fusion_sha256':hashlib.sha256(Path('mixed_slice/fusion.py').read_bytes()).hexdigest(),
              'notes':['Same GT, ROI, model, low confidence 0.001 and batch8 as original grid. P/R at output confidence 0.3.',
                       'Full fusion uses original fragment min-side20, truncation, stitching, rejection, class-aware IoS NMM0.5, ProbIoU NMS0.2, cross-class IoS NMM0.5.',
                       'Cross-class function is named NMS but actually calls class-agnostic IoS NMM. No tracking.',
                       'Two arms rerun independently with rotating order. Timing includes crop/model/mapping/fusion, excludes decode, GT and serialization.',
                       'This compares full postprocessing packages, not isolated attribution to each component.']}
    if (out/'protocol.json').exists() and read(out/'protocol.json')!=protocol:raise ValueError('Protocol mismatch')
    save(out/'protocol.json',protocol)
    torch.set_num_threads(4);e=Engine(cfg,out/'engine');e.warmup();gt=load_gt(set(indices),e.roi)
    stats={'ordinary_nms':[],'full_pipeline':[]}
    for order,index in enumerate(indices):
        frame=e.frame(index);names=list(stats)
        if order%2:names.reverse()
        for name in names:
            path=out/'frames'/f'{index:06d}_{name}.json'
            if path.exists():entry=read(path)
            else:
                times=[];posts=[]
                for _ in range(repeats):
                    sync();start=time.perf_counter();raw=e.raw(index,frame,windows,cached=False)
                    sync();post_start=time.perf_counter()
                    pred=e.fuse(raw) if name=='full_pipeline' else nms(raw,e.roi)
                    pred=sorted(pred,key=lambda d:-d['conf']);sync();end=time.perf_counter()
                    times.append(end-start);posts.append(end-post_start)
                tp=match(pred,gt[index])
                entry={'frame':index,'seconds':times,'post_seconds':posts,'raw_count':len(raw),'predictions':pred,'tp':tp.astype(int).tolist(),'target_cls':[d['cls'] for d in gt[index]]}
                save(path,entry)
            stats[name].append(entry)
        save(out/'progress.json',{'done':order+1,'total':len(indices)})
        print(f'completed {order+1}/{len(indices)} frame={index}',flush=True)
    rows=[]
    for name,entries in stats.items():
        tp=np.concatenate([np.array(x['tp'],bool).reshape(-1,10) for x in entries]);conf=np.array([d['conf'] for x in entries for d in x['predictions']]);pc=np.array([d['cls'] for x in entries for d in x['predictions']]);tc=np.array([c for x in entries for c in x['target_cls']])
        ap=ap_per_class(tp,conf,pc,tc,plot=False);selected=conf>=.3;ntp=int(tp[selected,0].sum())
        seconds=np.array([s for x in entries for s in x['seconds']]);posts=np.array([s for x in entries for s in x['post_seconds']])
        rows.append({'scheme':name,'frames':len(indices),'windows':len(windows),'P':ntp/max(1,int(selected.sum())),'R':ntp/max(1,len(tc)),
                     'mAP50':float(ap[5][:,0].mean()),'mAP50_95':float(ap[5].mean()),'ms_per_original_frame':float(seconds.mean()*1000),
                     'post_ms':float(posts.mean()*1000),'p95_ms':float(np.percentile(seconds,95)*1000),'original_frames_per_second':float(1/seconds.mean()),
                     'gt_instances':len(tc),'tp_conf03':ntp,'fp_conf03':int(selected.sum())-ntp,'fn_conf03':len(tc)-ntp,'class_ids':ap[6].tolist(),'per_class_ap':ap[5].tolist()})
    save(out/'summary.json',rows)
    lines=['# 640切片、25%重叠率：完整后处理补充实验','',f'同一批{len(indices)}帧、同一ROI、最终MobileNetV4+SlimNeck剪枝微调权重、batch8、FP32、输入640。每帧53片，重复测速{repeats}次。',
           'P/R为输出conf≥0.3的总体指标；AP及计时使用输入conf=0.001。耗时包括切片、模型调用、映射和后处理，不含解码、标注匹配和保存。',
           '', '|方案|P %|R %|mAP50 %|mAP50–95 %|检测 ms/原图|后处理 ms/原图|原图/s|TP|FP|FN|', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('|'+r['scheme']+'|'+'|'.join(f'{r[k]*100:.3f}' for k in ['P','R','mAP50','mAP50_95'])+'|'+'|'.join(f'{r[k]:.2f}' for k in ['ms_per_original_frame','post_ms','original_frames_per_second'])+'|'+'|'.join(str(r[k]) for k in ['tp_conf03','fp_conf03','fn_conf03'])+'|')
    lines+=['','完整流程：短边20px过滤→截断标记→碎片拼接→低质量碎片拒绝→同类别IoS-NMM(0.5)→同类别ProbIoU-NMS(0.2)→跨类别IoS-NMM(0.5)。原代码末步虽命名为跨类别NMS，实际为跨类别NMM。',
            '普通对照为按类别精确旋转IoU-NMS(0.5)。因此这是完整后处理组合的比较，无法单独归因于NMM或某个阈值。无跟踪。',
            'ROI筛选切片与框中心，图像像素保持原样。该视频曾用于开发，训练集重叠尚未核实。低置信度评估下的完整流程不等于conf=0.3部署流程；NMM选择最大面积框可能受低置信度候选影响。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',flush=True)


if __name__=='__main__':main()
