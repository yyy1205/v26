# -*- coding: utf-8 -*-
"""Unfused 3-frame visual control; fixed configurations, not a new selection run."""
from visualize_adaptive_experiment2 import ROOT,FRAMES
from experiment_whole_resolutions_png import render
from evaluate_slicing_gt import torch,load_gt,match
from mixed_slice.engine import Engine
from mixed_slice.core import read,save
from audit_slicing_detection_errors import matrix,human_pairs,audit
from pathlib import Path
from collections import Counter
import cv2

OUT=Path('outputs/adaptive_visual_no_post_20261206')
ARMS={'L640_R25':'Fixed 640/25%','L1280_R20':'Fixed 1280/20%','L1600_R20':'Selected 1600/20%','L1760_R20':'Fixed 1760/20%'}
def main():
    q=read(ROOT/'protocol.json');OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    e=Engine(q['config'],OUT/'engine');e.warmup();gt=load_gt(set(FRAMES),e.roi)
    assert e.model.model.end2end
    save(OUT/'protocol.json',{'frames':FRAMES,'config':q['config'],'arms':ARMS,'postprocessing':'None: no NMM, stitching, fragment filtering, short-side filtering or global suppression. Only decoding/confidence, coordinate restoration and ROI center filtering. End2end head has no regular NMS.','selection':'1600/20 was selected under full postprocessing; not reselected for this raw-output control.','evaluation':'Same class exact rotated IoU >= 0.5, confidence-ordered one-to-one; duplicate predictions count as FP.','new_inference':True})
    save(OUT/'render_settings.json',read('outputs/whole_resolution_slicing_png_20261206/render_settings.json'))
    save(OUT/'roi_parameters.json',read('outputs/whole_resolution_slicing_png_20261206/roi_parameters.json'))
    records=[]
    for f in FRAMES:
        frame=e.frame(f)
        for name,title in ARMS.items():
            path=OUT/'frames'/f'{f:06d}_{name}.json'
            if path.exists():entry=read(path);pred=entry['predictions']
            else:
                raw=e.raw(f,frame,q['schemes'][name],cached=False)
                pred=sorted([d for d in raw if e.roi.contains(d)],key=lambda d:-d['conf'])
                entry={'frame':f,'predictions':pred,'tp':match(pred,gt[f]).astype(int).tolist()};save(path,entry)
            mat=matrix(pred,gt[f]);pairs=human_pairs(pred,gt[f],mat);assert len(pairs)==sum(x[0] for x in entry['tp'])
            kinds,_,_=audit(pred,gt[f],mat,pairs);counts=Counter(kinds.values())
            # A short RAW title unambiguously distinguishes these figures from the fused version.
            label=title.replace('Fixed ','').replace('Selected ','')+' | RAW'
            im=render(frame,pred,gt[f],pairs,f,'slice',e.roi,label)
            folder=OUT/'png'/f'frame_{f:06d}';folder.mkdir(parents=True,exist_ok=True)
            image=folder/f'{name}_no_post.png';assert cv2.imwrite(str(image),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
            records.append({'frame':f,'scheme':name,'TP':len(pairs),'FP':len(pred)-len(pairs),'FN':len(gt[f])-len(pairs),'duplicate_FP':counts['duplicate_same_class'],'FP_types':dict(counts),'image':str(image)})
        print('Exported',f,flush=True)
    e.cap.release();save(OUT/'summary.json',records)
    lines=['# 实验二：无后处理可视化对照','', '四组均关闭应用层后处理，统一保留conf0.3、坐标还原和ROI过滤，网络输入640、batch8。补充1280+20%，其余三组复用已有原始预测。1600+20%沿用此前完整后处理下的所选配置；没有在无后处理条件下重新执行自适应选择。','', '原始预测包含重叠切片的重复框。FP不仅表示背景误检，也包含重复框、定位不匹配和类别错误。图像标题RAW表示无应用层后处理。','', '|帧号（仅定位文件）|配置|TP|FP|FN|其中重复FP|','|---|---|---:|---:|---:|---:|']
    for r in records:lines.append(f"|{r['frame']}|{r['scheme']}|{r['TP']}|{r['FP']}|{r['FN']}|{r['duplicate_FP']}|")
    lines+=['','12张独立5120×2700 PNG；所有框保留，每类错误仅在最密集300px邻域标一次FP/FN。沿用字号、双色加粗ROI，不在图中显示帧号。ROI参数区分显示和评价坐标。','', '640/1600/1760的切片布局参见outputs/adaptive_visual_experiment2_20261206/png。1280+20%使用15个ROI相交窗口。本对照用于观察切片原始输出与冗余，不单独证明当前自适应规则在无后处理条件下最优。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(records,flush=True)

if __name__=='__main__':main()
