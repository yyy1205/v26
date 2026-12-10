"""Recalibrate scene0193 ROI v2 with the frozen all24 soft085/lambda04 rule."""
import os
import sys
import time
import hashlib
import shutil
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
from evaluate_slicing_gt import torch
import numpy as np
import cv2
from mixed_slice.core import read, save, grid, window, assignment
from mixed_slice.engine import Engine, sync
from scene_slice.policy import samples, covered_scope
from scene_slice.soft_selection import soft_mass, utility
from audit_slicing_detection_errors import matrix, human_pairs
from run_fragment_ablation_30s import load_gt

OUT = ROOT/'outputs/scene2_0193_roi_v2_soft085_lambda04_20261209'

def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--all-windows',action='store_true',help='Infer all full-frame windows; retain ROI filtering of detections.')
    parser.add_argument('--weight',type=float,default=.4)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.out.resolve()
    assert args.weight>=0
    OUT.mkdir(exist_ok=True)
    cfg = read(ROOT/'configs/scene2_0193_experiment_roi_v2.json')
    inputs = OUT/'inputs'
    inputs.mkdir(exist_ok=True)
    roi_path = inputs/'roi.json'
    if not roi_path.exists(): shutil.copy2(cfg['roi']['path'], roi_path)
    assert roi_path.read_bytes() == Path(cfg['roi']['path']).read_bytes()
    cfg['roi']['path'] = str(roi_path)
    cfg['output'] = str(OUT)
    cfg['sampling'].update(calibration_frames=100, validation_frames=100)
    cfg['benchmark']['repeats'] = 3
    save(OUT/'config.json', cfg)
    torch.set_num_threads(4)
    e = Engine(cfg, OUT/'engine')
    split = samples(e.count, e.fps, cfg['sampling'])
    assert not set(split['calibration']) & set(split['validation'])
    save(OUT/'samples.json', split)
    def in_roi(ws):
        if args.all_windows:return ws
        return [w for w in ws if e.roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    schemes = {f'L{s}_R{round(r*100)}': in_roi(grid(e.width,e.height,s,r))
               for s in cfg['candidates']['sizes'] for r in cfg['candidates']['overlap_ratios']}
    def axis(length): return sorted({0,length-640,*range(240,length-640+1,480)})
    shifted = in_roi([window(x,y,640,e.width,e.height) for y in axis(e.height) for x in axis(e.width)])
    novel = {w['id'] for w in shifted} - {w['id'] for w in schemes['L640_R25']}
    assert len(schemes)==24 and novel
    assert all(covered_scope(ws,e.width,e.height,e.roi) for ws in [*schemes.values(),shifted])
    protocol = dict(config=cfg, schemes=schemes, shifted_windows=shifted, samples=split,
        soft_iou_low=.5, soft_iou_full=.85, weight=args.weight, reference_support_iou_strict=.8,
        skip_roi_disjoint_windows=not args.all_windows,roi_detection_filtering=True,
        objective=f'200*soft_mass/(reference_count+candidate_count)-{args.weight:g}*log2(T/T640_R25)',
        postprocessing='Original all24 full Engine.fuse pipeline, including truncation/stitching and cross-class suppression; distinct from tracking C_ios_area ablation.',
        sampling_scope='Entire original0193 video, temporally separated blocks; same known development scene, not an unseen-scene test.',
        selection_uses_GT=False, repeats=3,
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__).resolve(),ROOT/'scene_slice/soft_selection.py',ROOT/'mixed_slice/engine.py',ROOT/'mixed_slice/fusion.py']})
    if (OUT/'protocol.json').exists(): assert read(OUT/'protocol.json')==protocol
    save(OUT/'protocol.json',protocol)
    gt_source = ROOT/'outputs/scene2_0193_segment1_roi_v2_iou010/inputs/mota02.xml'
    gt_path = inputs/'mota02.xml'
    if not gt_path.exists(): shutil.copy2(gt_source,gt_path)
    assert gt_path.read_bytes()==gt_source.read_bytes()
    gt = load_gt(e.count,e.roi,gt_path)
    e.warmup()
    results = {}; begun=time.perf_counter()
    for stage in ['calibration','validation']:
        stats={n:[] for n in schemes}; soft={n:[] for n in schemes}
        for i,f in enumerate(split[stage]):
            image=e.frame(f); entries={}
            names=list(schemes);names=names[i%24:]+names[:i%24]
            for name in names:
                path=OUT/stage/'frames'/f'{f:06d}_{name}.json'
                if path.exists(): entry=read(path)
                else:
                    times=[]
                    for _ in range(3):
                        sync();start=time.perf_counter()
                        pred=sorted(e.detect(f,image,schemes[name],cached=False),key=lambda d:-d['conf'])
                        sync();times.append(time.perf_counter()-start)
                    entry=dict(frame=f,seconds=times,predictions=pred)
                    save(path,entry)
                entries[name]=entry;stats[name].append(entry)
            if stage=='calibration':
                path=OUT/'references'/f'{f:06d}.json'
                if path.exists(): reference=read(path)['reliable']
                else:
                    alt=e.detect(f,image,shifted,cached=False)
                    original=entries['L640_R25']['predictions']
                    mat=matrix(original,alt);valid=mat>.8
                    if original and alt:
                        valid &= np.array([d['cls'] for d in original])[:,None]==np.array([d['cls'] for d in alt])[None]
                        valid &= np.array([bool(set(d.get('sources',[])) & novel) for d in alt])[None]
                    pairs=assignment(mat,valid);supported={a for a,b in pairs}
                    reference=[d for j,d in enumerate(original) if j in supported]
                    save(path,dict(reliable=reference,original_count=len(original),shifted=alt,matched_pairs=pairs))
                for name,entry in entries.items():
                    pred=entry['predictions']
                    mass=soft_mass(matrix(reference,pred),[d['cls'] for d in reference],[d['cls'] for d in pred],full=.85)
                    soft[name].append(dict(frame=f,reference_count=len(reference),candidate_count=len(pred),soft_mass=mass))
            elapsed=time.perf_counter()-begun
            save(OUT/'progress.json',dict(stage=stage,completed=i+1,total=100,elapsed_seconds=elapsed))
            print(stage,i+1,'/100',f'frame={f} elapsed={elapsed:.1f}s',flush=True)
        rows=[]
        for name,entries in stats.items():
            times=np.array([t for x in entries for t in x['seconds']])
            row=dict(scheme=name,windows=len(schemes[name]),mean_ms=float(times.mean()*1000),p95_ms=float(np.percentile(times,95)*1000))
            if stage=='calibration':
                nr=sum(x['reference_count'] for x in soft[name]);nc=sum(x['candidate_count'] for x in soft[name]);m=sum(x['soft_mass'] for x in soft[name])
                assert nr>0
                row.update(soft_F1_percent=200*m/(nr+nc),reference_count=nr,candidate_count=nc)
            else:
                tp=ng=npred=0
                for entry in entries:
                    pred=entry['predictions'];g=gt[entry['frame']]
                    tp+=len(human_pairs(pred,g,matrix(pred,g)));ng+=len(g);npred+=len(pred)
                precision=tp/max(npred,1);recall=tp/max(ng,1)
                row.update(P=precision,R=recall,F1=2*tp/max(npred+ng,1),TP=tp,FP=npred-tp,FN=ng-tp,gt_instances=ng)
            rows.append(row)
        results[stage]=rows;save(OUT/stage/'summary.json',rows)
        if stage=='calibration':
            tref=next(r['mean_ms'] for r in rows if r['scheme']=='L640_R25')
            for row in rows:
                row['score']=utility(row['soft_F1_percent'],row['mean_ms'],tref,args.weight)
                row['score_lambda04']=utility(row['soft_F1_percent'],row['mean_ms'],tref,.4)
                row['score_lambda05']=utility(row['soft_F1_percent'],row['mean_ms'],tref,.5)
            ranking=sorted(rows,key=lambda r:(-r['score'],r['mean_ms'],r['scheme']))
            selected=ranking[0]['scheme']
            save(OUT/'calibration_ranking.json',ranking);save(OUT/'soft_per_frame.json',soft)
            save(OUT/'selected.json',dict(frozen=True,scheme=selected,windows=schemes[selected],config=cfg,selected_before_validation=True))
            print('SELECTED',selected,flush=True)
            preview=e.roi.preview(e.frame(0))
            for w in schemes[selected]:cv2.rectangle(preview,(w['x'],w['y']),(w['x']+w['valid_w']-1,w['y']+w['valid_h']-1),(255,160,20),3)
            cv2.imwrite(str(OUT/'selected_layout.jpg'),preview)
    save(OUT/'summary.json',dict(selected=selected,calibration_ranking=ranking,validation=results['validation']))
    lines=['# 0193 新 ROI 自适应切片标定','',f'选择：{selected}。原配置：L1600_R20。',
        '沿用完整24组软评分：IoU 0.5–0.85，λ=0.4；640原网格与错位网格同类IoU>0.8一致性参考。',
        '整段视频按时间块划分标定100帧、验证100帧，每组每帧3次；先冻结选择，再评估验证。人工标注不参与选型。',
        '使用最近完整切片实验的完整后处理；与当前跟踪实验的C_ios_area后处理有差异，正式接入跟踪前需另行核对。',
        '同一已知场景的时间留出验证，不代表未见场景验证。耗时含检测完整流程，不含解码、评估和保存。','',
        '|配置|切片数|软F1 %|标定ms|分数|','|---|---:|---:|---:|---:|']
    for r in ranking:lines.append(f"|{r['scheme']}|{r['windows']}|{r['soft_F1_percent']:.4f}|{r['mean_ms']:.2f}|{r['score']:.4f}|")
    lines+=['','|配置|验证P %|验证R %|验证F1 %|FP|FN|验证ms|','|---|---:|---:|---:|---:|---:|---:|']
    for r in results['validation']:lines.append(f"|{r['scheme']}|{r['P']*100:.3f}|{r['R']*100:.3f}|{r['F1']*100:.3f}|{r['FP']}|{r['FN']}|{r['mean_ms']:.2f}|")
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    e.cap.release();print('DONE',flush=True)

if __name__=='__main__':main()
