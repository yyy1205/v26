# -*- coding: utf-8 -*-
"""Experiment 2: identical-frame visual comparison of frozen slicing configurations."""
from experiment_whole_resolutions_png import render,display_roi_polygons
from evaluate_slicing_gt import load_gt,match
from mixed_slice.core import read,save,file_id
from mixed_slice.roi import ROI
from audit_slicing_detection_errors import matrix,human_pairs
from pathlib import Path
import cv2
import numpy as np

ROOT=Path('outputs/all24_full_soft085_lambda04_20261204')
OUT=Path('outputs/adaptive_visual_experiment2_20261206')
ARMS={'L640_R25':'Fixed 640/25%','L1600_R20':'Selected 1600/20%','L1760_R20':'Fixed 1760/20%'}
FRAMES=[635,1741,3030]

def layout(frame,windows,roi,title):
    im=frame.copy();overlay=im.copy()
    coverage=np.zeros(frame.shape[:2],np.uint8)
    for w in windows:coverage[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']]+=1
    # Only overlap receives a light white tint, with no modification to source images.
    alpha=np.where(coverage>1,.18,0).astype(np.float32)[...,None]
    im=(im*(1-alpha)+255*alpha).astype(np.uint8)
    for w in windows:
        a=(w['x'],w['y']);b=(w['x']+w['valid_w']-1,w['y']+w['valid_h']-1)
        cv2.rectangle(im,a,b,(35,35,35),7,cv2.LINE_AA);cv2.rectangle(im,a,b,(235,235,235),3,cv2.LINE_AA)
    for p in display_roi_polygons(roi):cv2.polylines(im,[np.asarray(p['pts'],np.int32)],True,(0,220,255) if p['mode']==1 else (255,140,0),8,cv2.LINE_AA)
    lines=[title,f'{len(windows)} windows','White: tile edges','Tint: overlap']
    font=cv2.FONT_HERSHEY_SIMPLEX;scale=4.;thick=6
    width=max(cv2.getTextSize(t,font,scale,thick)[0][0] for t in lines)+48
    cv2.rectangle(im,(15,15),(15+width,515),(25,25,25),-1)
    for k,t in enumerate(lines):cv2.putText(im,t,(39,120+120*k),font,scale,(245,245,245),thick,cv2.LINE_AA)
    return im

def main():
    q=read(ROOT/'protocol.json');roi=ROI(q['config']['roi'],5120,2700);gt=load_gt(set(FRAMES),roi)
    assert all(f in q['validation_frames'] for f in FRAMES)
    selection=read(ROOT/'lambda05'/'selected.json');assert selection['scheme']=='L1600_R20'
    OUT.mkdir(exist_ok=True)
    settings=read('outputs/whole_resolution_slicing_png_20261206/render_settings.json')
    settings.update(layout_tile_line_colors_BGR=[[35,35,35],[235,235,235]],layout_tile_line_thicknesses=[7,3],layout_overlap_white_alpha=.18)
    save(OUT/'render_settings.json',settings)
    save(OUT/'roi_parameters.json',read('outputs/whole_resolution_slicing_png_20261206/roi_parameters.json'))
    save(OUT/'protocol.json',{'frames':FRAMES,'arms':ARMS,'config':q['config'],'windows':{n:q['schemes'][n] for n in ARMS},'selection_source':str(ROOT/'lambda05'/'selected.json'),'selection_rule':'Frozen logarithmic utility lambda0.5, soft-full IoU0.85; not normalized utility.','all_arms_full_postprocessing':True,'prediction_source':str(ROOT/'validation'/'frames'),'new_inference':False,'limitations':'Qualitative explanation of previous selected configuration, not new independent proof of selection optimality. No GT-based selection or changes to predictions.'})
    cap=cv2.VideoCapture(q['config']['video']);manifest=[];differences=[]
    for f in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read();assert ok
        folder=OUT/'png'/f'frame_{f:06d}';folder.mkdir(parents=True,exist_ok=True)
        per={}
        for name,title in ARMS.items():
            src=ROOT/'validation'/'frames'/f'{f:06d}_{name}.json';entry=read(src);pred=entry['predictions']
            pairs=human_pairs(pred,gt[f],matrix(pred,gt[f]));assert len(pairs)==sum(t[0] for t in entry['tp'])
            matched=set(map(int,pairs.values()));per[name]=matched
            for kind,im in [('detections',render(frame,pred,gt[f],pairs,f,'slice',roi,title)),('layout',layout(frame,q['schemes'][name],roi,title))]:
                path=folder/f'{name}_{kind}.png';assert cv2.imwrite(str(path),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
                manifest.append({'frame':f,'scheme':name,'kind':kind,'path':str(path),'size':[im.shape[1],im.shape[0]],'TP':len(pairs),'FP':len(pred)-len(pairs),'FN':len(gt[f])-len(pairs),'windows':len(q['schemes'][name]),'source':file_id(src)})
        for name in ['L640_R25','L1760_R20']:
            differences.append({'frame':f,'comparison':name,'selected_only_GT_indices':sorted(per['L1600_R20']-per[name]),'comparison_only_GT_indices':sorted(per[name]-per['L1600_R20'])})
        print('Exported',f,flush=True)
    cap.release();save(OUT/'png_manifest.json',manifest);save(OUT/'matched_target_differences.json',differences)
    lines=['# 实验二：自适应切片结果可视化','', '复用同轮实验的完整后处理结果。固定640+25%、所选1600+20%、固定1760+20%在相同验证帧上分别绘制。当前所选参数来自对数评分lambda=0.5、软匹配满分IoU=0.85，未使用归一化评分重新选择。','', '每帧每方案输出一张检测图、一张切片布局图，总计18张5120×2700独立PNG，无组图，不重新推理。布局图白线为实际窗口边缘，淡白色区域为至少两个窗口覆盖的重叠区域。黄色ROI保留内部，蓝色ROI排除内部；显示与评价坐标差异已记录。','', '|帧号（仅用于定位文件）|配置|窗口数|TP|FP|FN|','|---|---|---:|---:|---:|---:|']
    for r in manifest:
        if r['kind']=='detections':lines.append(f"|{r['frame']}|{r['scheme']}|{r['windows']}|{r['TP']}|{r['FP']}|{r['FN']}|")
    lines+=['','固定640窗口53个，所选1600窗口8个，1760同样8个。窗口减少不等于同倍数加速，实际耗时应引用同轮定量结果。','', '三帧均为预先使用的验证帧，不按本次差异大小筛选。1760是中性比较候选，不能预设它必然更差；视觉结果用于解释选择，而非独立证明自适应规则优于所有固定方案。仅在错误最密集处标一次FP/FN；所有预测框和漏检框保留。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print([r for r in manifest if r['kind']=='detections'],flush=True)

if __name__=='__main__':main()
