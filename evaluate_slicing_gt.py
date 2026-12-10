"""Human-GT slicing audit; existing policies frozen, no tracker or GT-based tuning."""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
from prune_mobilenetv4_obb import torch
import cv2
import numpy as np
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save, grid
from ultralytics.utils.metrics import ap_per_class

GT = Path(r'D:\ultralytics-8.1.41\outputs\v8e53-2condence_20260521_150313\mota.xml')
OLD = Path('outputs/scene_slices_0037_geometry_iou08')


def load_gt(indices, roi):
    result=defaultdict(list)
    labels={'car':0,'truck':1,'bus':2}
    for _, node in ET.iterparse(GT, events=['end']):
        if node.tag!='track': continue
        for b in node.findall('box'):
            f=int(b.get('frame'))
            if f not in indices or b.get('outside')=='1':continue
            x,y,x2,y2=[float(b.get(k)) for k in ['xtl','ytl','xbr','ybr']]
            d={'xywhr':[(x+x2)/2,(y+y2)/2,x2-x,y2-y,np.deg2rad(float(b.get('rotation','0')))],'cls':labels[node.get('label')]}
            if roi.contains(d):result[f].append(d)
        node.clear()
    return result


def nms(raw, roi):
    raw=[d for d in raw if roi.contains(d)]
    keep=[]
    for cls in range(3):
        group=[d for d in raw if d['cls']==cls]
        if not group:continue
        boxes=[((d['xywhr'][0],d['xywhr'][1]),(d['xywhr'][2],d['xywhr'][3]),float(np.degrees(d['xywhr'][4]))) for d in group]
        ids=cv2.dnn.NMSBoxesRotated(boxes,[d['conf'] for d in group],.0009,.5)
        keep.extend(group[int(i)] for i in np.asarray(ids).reshape(-1))
    return sorted(keep,key=lambda d:-d['conf'])


def match(pred, target):
    # Exact polygon IoU; confidence-ordered one-to-one matching at each threshold.
    def polys(ds):
        return [cv2.boxPoints(((float(d['xywhr'][0]),float(d['xywhr'][1])),(float(d['xywhr'][2]),float(d['xywhr'][3])),float(np.degrees(d['xywhr'][4])))) for d in ds]
    pp,gg=polys(pred),polys(target)
    mat=np.zeros((len(pred),len(target)))
    if pp and gg:
        pa,ga=np.asarray(pp),np.asarray(gg)
        possible=(np.all(pa.max(1)[:,None]>ga.min(1)[None],axis=2)
                  &np.all(ga.max(1)[None]>pa.min(1)[:,None],axis=2)
                  &(np.array([d['cls'] for d in pred])[:,None]==np.array([d['cls'] for d in target])[None]))
        for i,j in zip(*np.where(possible)):
            p,g=pp[i],gg[j]
            inter=max(0.,cv2.intersectConvexConvex(p,g)[0])
            mat[i,j]=min(1.,inter/max(1e-9,abs(cv2.contourArea(p))+abs(cv2.contourArea(g))-inter))
    tp=np.zeros((len(pred),10),bool)
    for k,threshold in enumerate(np.linspace(.5,.95,10)):
        used=set()
        for i in range(len(pred)):
            choices=[j for j in np.where(mat[i]>=threshold)[0] if j not in used]
            if choices:
                j=max(choices,key=lambda j:mat[i,j]);used.add(j);tp[i,k]=True
    return tp


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--frames',type=int,default=120);parser.add_argument('--repeats',type=int,default=3);parser.add_argument('--out',default='outputs/slicing_human_gt_20261202');parser.add_argument('--ratio-grid',action='store_true');args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cfg=read('mixed_slices_0037_roi.json')
    cfg['model']='runs/obb/prune_slimneck_200_20/finetune/weights/best.pt'
    cfg['roi']['mode']='filter_only';cfg['inference']['confidence']=.001
    cfg['benchmark']['warmup_batches']=10
    e=Engine(cfg,out/'engine');e.warmup()
    oldsamples=read(OLD/'samples.json')
    # Select only old validation blocks; exclude calibration frames and 15-frame guard.
    mixedsamples=read('outputs/mixed_slices_0037_roi_frag20/samples.json')
    cal=set(oldsamples['calibration'])|set(mixedsamples['calibration'])
    pool=[i for b in mixedsamples['blocks'] if b['split']=='validation' for i in range(b['start']+15,b['end_exclusive']-15) if all(abs(i-c)>15 for c in cal)]
    indices=sorted(set(pool[int(i)] for i in np.linspace(0,len(pool)-1,min(args.frames,len(pool)))))
    gt=load_gt(set(indices),e.roi)
    schemes={} if args.ratio_grid else {'whole':None}
    for size in ([640,800,960,1120,1280] if args.ratio_grid else [640,960,1280]):
        for ratio in ([.15,.20,.25] if args.ratio_grid else [.25]):
            name=f'L{size}_R{round(ratio*100)}' if args.ratio_grid else 'fixed_'+str(size)
            schemes[name]=[w for w in grid(e.width,e.height,size,ratio) if e.roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    if not args.ratio_grid:schemes['frozen_candidate_1600']=read(OLD/'selected.json')['selected_plan']['windows']
    protocol={'frames':indices,'gt':str(GT),'config':cfg,'schemes':schemes,'repeats':args.repeats,'notes':['Candidate comparison on development video; not independent verification of a selected adaptive policy.' if args.ratio_grid else 'Transferred frozen 1600 candidate from old model; original reference validation failed.','Development video previously used for tuning; training overlap not verified.','Exact rotated polygon IoU; class-wise NMS 0.5 for all arms; no fragment/min-side/track filtering.','P/R micro-averaged at confidence 0.3; AP macro-averaged over GT classes, predictions down to 0.001.','Latency includes crop, model preprocessing/inference/postprocessing, CPU mapping, ROI filtering and global NMS; excludes video decoding, GT matching and saving. Whole-image batch=1; slices batch up to 8.']}
    if (out/'protocol.json').exists() and read(out/'protocol.json')!=protocol:raise ValueError('Protocol mismatch; use a new output directory')
    save(out/'protocol.json',protocol)
    stats={name:[] for name in schemes}
    for order,index in enumerate(indices):
        frame=e.frame(index)
        names=list(schemes);names=names[order%len(names):]+names[:order%len(names)]
        for name in names:
            path=out/'frames'/f'{index:06d}_{name}.json'
            if path.exists():entry=read(path)
            else:
                times=[]
                for _ in range(args.repeats):
                    sync();start=time.perf_counter()
                    if schemes[name] is None:
                        r=e.predict([frame])[0];raw=[]
                        if r.obb is not None:
                            if len(r.obb)>=cfg['inference']['max_det']:raise RuntimeError('max_det reached')
                            for box,c,s in zip(r.obb.xywhr.cpu().numpy(),r.obb.cls.cpu().numpy(),r.obb.conf.cpu().numpy()):raw.append({'xywhr':box.tolist(),'cls':int(c),'conf':float(s)})
                    else:raw=e.raw(index,frame,schemes[name],cached=False)
                    pred=nms(raw,e.roi);sync();times.append(time.perf_counter()-start)
                tp=match(pred,gt[index])
                entry={'frame':index,'seconds':times,'predictions':pred,'tp':tp.astype(int).tolist(),'target_cls':[d['cls'] for d in gt[index]]}
                save(path,entry)
            stats[name].append(entry)
        print(f'completed {order+1}/{len(indices)} frame={index}',flush=True)
        save(out/'progress.json',{'done':order+1,'total':len(indices)})
    rows=[]
    for name,entries in stats.items():
        tp=np.concatenate([np.array(x['tp'],bool).reshape(-1,10) for x in entries]);conf=np.array([d['conf'] for x in entries for d in x['predictions']]);pc=np.array([d['cls'] for x in entries for d in x['predictions']]);tc=np.array([c for x in entries for c in x['target_cls']])
        ap=ap_per_class(tp,conf,pc,tc,plot=False)
        selected=conf>=.3;n_tp=int(tp[selected,0].sum());seconds=np.array([s for x in entries for s in x['seconds']])
        rows.append({'scheme':name,'windows':1 if schemes[name] is None else len(schemes[name]),'P':n_tp/max(1,int(selected.sum())),'R':n_tp/max(1,len(tc)),'mAP50':float(ap[5][:,0].mean()),'mAP50_95':float(ap[5].mean()),'ms_per_original_frame':float(seconds.mean()*1000),'original_frames_per_second':float(1/seconds.mean()),'gt_instances':len(tc),'per_class_ap':ap[5].tolist(),'class_ids':ap[6].tolist()})
    save(out/'summary.json',rows)
    lines=['# 原始视频人工标注切分对照实验','',f'本次共{len(indices)}帧，每组合重复测速{args.repeats}次，实际帧号见 protocol.json。P/R 为 conf=0.3 的总体指标；AP 使用 conf≥0.001 的预测。旋转多边形 IoU，与此前验证器的匹配口径不同，不直接拼接数值。','','|方案|切片数|P %|R %|mAP50 %|mAP50–95 %|完整检测 ms/原图|原图/s|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('|'+r['scheme']+'|'+str(r['windows'])+'|'+'|'.join(f'{r[k]*100:.3f}' for k in ['P','R','mAP50','mAP50_95'])+f"|{r['ms_per_original_frame']:.2f}|{r['original_frames_per_second']:.2f}|")
    lines+=['','本次为候选组合比较，不等于选定自适应策略的独立验证。此视频曾用于开发，尚未核对训练集重叠。ROI用于过滤无交集切片及中心在ROI外的预测/标注，保留原始图像像素。统一采用普通旋转NMS，不启用碎片感知、NMM或跟踪。测速在低置信度评估配置下进行，不等同于部署conf=0.3的速度。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',flush=True)


if __name__=='__main__':main()
