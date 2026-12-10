# -*- coding: utf-8 -*-
"""Add matched full/raw 640/20 visualizations without modifying prior experiment data."""
from visualize_adaptive_experiment2 import ROOT,FRAMES
from experiment_whole_resolutions_png import render
from evaluate_slicing_gt import torch,load_gt,match
from mixed_slice.engine import Engine
from mixed_slice.core import read,save,file_id
from audit_slicing_detection_errors import matrix,human_pairs,audit
from pathlib import Path
from collections import Counter
import cv2

OUT=Path('outputs/adaptive_visual_640_r20_pair_20261206')
def main():
    q=read(ROOT/'protocol.json');cfg=q['config'];name='L640_R20';windows=q['schemes'][name]
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');e.warmup();gt=load_gt(set(FRAMES),e.roi)
    assert e.model.model.end2end
    save(OUT/'protocol.json',{'frames':FRAMES,'scheme':name,'windows':windows,'config':cfg,'full':'Reuse complete postprocessing predictions from original full24 validation.','raw':'New inference; no min-side gate, fragments, stitching, NMM or global suppression; keep confidence0.3, coordinates and ROI center filtering.','input_size':640,'batch_size':8,'GT_matching':'Same-class exact rotated IoU>=0.5 confidence ordered one-to-one.','timing':'No new speed comparison; qualitative supplement only.'})
    for fn in ['render_settings.json','roi_parameters.json']:save(OUT/fn,read(Path('outputs/whole_resolution_slicing_png_20261206')/fn))
    rows=[]
    for f in FRAMES:
        frame=e.frame(f);src=ROOT/'validation'/'frames'/f'{f:06d}_{name}.json'
        full=read(src);rawpath=OUT/'frames'/f'{f:06d}_raw.json'
        if rawpath.exists():raw=read(rawpath)
        else:
            ds=e.raw(f,frame,windows,cached=False);ds=sorted([d for d in ds if e.roi.contains(d)],key=lambda d:-d['conf'])
            raw={'frame':f,'predictions':ds,'tp':match(ds,gt[f]).astype(int).tolist()};save(rawpath,raw)
        for mode,entry in [('FULL',full),('RAW',raw)]:
            pred=entry['predictions'];mat=matrix(pred,gt[f]);pairs=human_pairs(pred,gt[f],mat)
            assert len(pairs)==sum(t[0] for t in entry['tp'])
            kinds,_,_=audit(pred,gt[f],mat,pairs);counts=Counter(kinds.values())
            im=render(frame,pred,gt[f],pairs,f,'slice',e.roi,'640/20% | '+mode)
            folder=OUT/'png'/f'frame_{f:06d}';folder.mkdir(parents=True,exist_ok=True)
            path=folder/('L640_R20_'+('full_post' if mode=='FULL' else 'no_post')+'.png')
            assert cv2.imwrite(str(path),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
            rows.append({'frame':f,'mode':mode,'TP':len(pairs),'FP':len(pred)-len(pairs),'FN':len(gt[f])-len(pairs),'duplicate_FP':counts['duplicate_same_class'],'FP_types':dict(counts),'image':str(path),'source':file_id(src if mode=='FULL' else rawpath)})
        print('Exported',f,flush=True)
    e.cap.release();save(OUT/'summary.json',rows)
    lines=['# 640切片、20%重叠率：完整后处理与无后处理可视化','',f'相同3帧，网络输入640、batch8、conf0.3；{len(windows)}个ROI相交窗口。FULL为完整后处理，RAW仅保留模型解码/置信度、坐标还原和ROI过滤。图上无帧号，使用路径定位。','', '|帧号|处理|TP|FP|FN|其中重复FP|','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['frame']}|{r['mode']}|{r['TP']}|{r['FP']}|{r['FN']}|{r['duplicate_FP']}|")
    lines+=['','共6张独立5120×2700 PNG。RAW保留重复框，FP不等同于背景误检。所有预测及漏检框保留，FP/FN文字每类仅在最密集区域标一次。黄色ROI保留内部，蓝色ROI排除内部；显示贴边调整与原始评价坐标分别保存在roi_parameters.json。','', '完整后处理复用原始24组验证缓存，无后处理补做当前3帧推理；未改变模型、ROI评价、匹配规则或自适应选择。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print([{k:r[k] for k in ['frame','mode','TP','FP','FN','duplicate_FP']} for r in rows],flush=True)
if __name__=='__main__':main()
