# -*- coding: utf-8 -*-
"""Paired whole/sliced validation and traceable qualitative plates for section 3.3.6."""
from pathlib import Path
import time
import hashlib
from evaluate_slicing_gt import torch, load_gt, match
from mixed_slice.engine import Engine, sync
from mixed_slice.core import read, save, detection, points
from audit_slicing_detection_errors import matrix, human_pairs
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

ROOT=Path('outputs/all24_full_soft085_lambda04_20261204')
OUT=Path('outputs/slicing_visualization_20261204')
NAMES=['whole','L640_R25','L1600_R20']
LABELS=['Whole image','640 / 25%','1600 / 20%']

def main():
    protocol=read(ROOT/'protocol.json'); frames=protocol['validation_frames']; cfg=protocol['config']
    OUT.mkdir(exist_ok=True)
    plan={'config':cfg,'frames':frames,'arms':NAMES,'repeats':3,'representative_frames':[frames[12],frames[43],frames[81]],
          'selection':'1600/20 is frozen from previous logarithmic utility; normalized utility has NOT been adopted.',
          'timing':'Fresh interleaved measurements for all three arms; exclude decode, evaluation, file I/O.',
          'figure_contract':'Image plates: test slicing necessity, show window reduction, disclose failures. Same pixels and crops across columns; no image enhancement. PNG 300dpi and PDF with editable text.',
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(OUT/'protocol.json',plan)
    torch.set_num_threads(4); e=Engine(cfg,OUT/'engine'); e.warmup(); gt=load_gt(set(frames),e.roi)
    def whole(frame):
        r=e.predict([e.roi.apply(frame)])[0]; raw=[]
        if r.obb is not None:
            assert len(r.obb)<cfg['inference']['max_det']
            for b,c,s in zip(r.obb.xywhr.cpu().numpy(),r.obb.cls.cpu().numpy(),r.obb.conf.cpu().numpy()):
                raw.append(detection(b,c,s,['whole'],[0,0,e.width,e.height]))
        return e.fuse(raw)
    # Warm both actual full-image and slice paths before measurements.
    first=e.frame(frames[0])
    whole(first)
    for name in NAMES[1:]:e.detect(frames[0],first,protocol['schemes'][name],cached=False)
    entries={n:{} for n in NAMES}; start=time.time()
    for k,f in enumerate(frames):
        frame=e.frame(f)
        for name in NAMES[k%3:]+NAMES[:k%3]:
            path=OUT/'frames'/f'{f:06d}_{name}.json'
            if path.exists(): row=read(path)
            else:
                times=[]
                for _ in range(3):
                    sync(); t=time.perf_counter()
                    pred=whole(frame) if name=='whole' else e.detect(f,frame,protocol['schemes'][name],cached=False)
                    pred=sorted(pred,key=lambda d:-d['conf']);sync();times.append(time.perf_counter()-t)
                row={'frame':f,'predictions':pred,'seconds':times,'tp':match(pred,gt[f]).astype(int).tolist(),'gt_count':len(gt[f])}
                save(path,row)
            entries[name][f]=row
        if k%5==0 or k==99:print(f'validation {k+1}/100 elapsed={time.time()-start:.1f}s',flush=True)
        save(OUT/'progress.json',{'completed':k+1,'total':100})
    rows=[]
    for name in NAMES:
        items=list(entries[name].values());tp=sum(sum(a[0] for a in x['tp']) for x in items);npred=sum(len(x['predictions']) for x in items);ng=sum(x['gt_count'] for x in items)
        times=np.array([t for x in items for t in x['seconds']]);p=tp/max(npred,1);r=tp/ng
        rows.append(dict(scheme=name,TP=tp,FP=npred-tp,FN=ng-tp,P=p,R=r,F1=2*p*r/max(p+r,1e-12),mean_ms=float(times.mean()*1000),fps=float(1/times.mean()),p95_ms=float(np.percentile(times,95)*1000)))
    save(OUT/'summary.json',rows);print(rows,flush=True)
    audit={}
    for f in frames:
        audit[f]={}
        for name in NAMES:
            pred=entries[name][f]['predictions']; pairs=human_pairs(pred,gt[f],matrix(pred,gt[f]))
            assert len(pairs)==sum(x[0] for x in entries[name][f]['tp'])
            audit[f][name]={'pairs':pairs,'fn':[j for j in range(len(gt[f])) if j not in pairs.values()], 'fp':[i for i in range(len(pred)) if i not in pairs]}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    def panel(ax,frame,f,name=None,crop=None,title=None):
        ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        if name is None:
            for d in gt[f]:ax.add_patch(Polygon(points(d['xywhr']),fill=False,edgecolor='#00BFFF',linewidth=.8,linestyle='--'))
        else:
            rec=audit[f][name];pred=entries[name][f]['predictions']
            for i,d in enumerate(pred):ax.add_patch(Polygon(points(d['xywhr']),fill=False,edgecolor='#00BFFF' if i in rec['pairs'] else '#FF8C00',linewidth=.8))
            for j in rec['fn']:ax.add_patch(Polygon(points(gt[f][j]['xywhr']),fill=False,edgecolor='#FF44CC',linewidth=1,linestyle='--'))
        if crop:
            x,y,w,h=crop;ax.set_xlim(x,x+w);ax.set_ylim(y+h,y)
        ax.set_axis_off();ax.set_title(title or '',fontsize=9)
    def export(fig,name):
        fig.savefig(figs/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(figs/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(12,7),constrained_layout=True)
    for i,f in enumerate(plan['representative_frames']):
        frame=e.frame(f)
        for j,name in enumerate(NAMES):
            a=audit[f][name];panel(axs[i,j],frame,f,name,title=f'{LABELS[j]} | frame {f}\nTP {len(a["pairs"])} / FP {len(a["fp"])} / FN {len(a["fn"])}')
    fig.suptitle('Same validation frames | cyan: TP, orange: FP, magenta dashed: FN',fontsize=11)
    export(fig,'01_same_frame_comparison')
    # Representative local detail: fixed smallest GT object missed by whole but recovered by selected, or smallest GT.
    local=[]
    for f in plan['representative_frames']:
        recovered=set(audit[f]['L1600_R20']['pairs'].values()); eligible=[j for j in audit[f]['whole']['fn'] if j in recovered]
        j=min(eligible or list(range(len(gt[f]))),key=lambda j:gt[f][j]['xywhr'][2]*gt[f][j]['xywhr'][3])
        local.append((f,j,'Small target detail'))
    def crop_for(f,j):
        x,y=gt[f][j]['xywhr'][:2];return [max(0,min(e.width-700,x-350)),max(0,min(e.height-430,y-215)),700,430]
    fig,axs=plt.subplots(3,4,figsize=(12,6.5),constrained_layout=True)
    for i,(f,j,reason) in enumerate(local):
        frame=e.frame(f);crop=crop_for(f,j)
        for col,name in enumerate([None]+NAMES):panel(axs[i,col],frame,f,name,crop,title=f'{"Human GT" if name is None else LABELS[col-1]} | {f}')
    fig.suptitle('Identical local crops | GT: dashed cyan; TP: solid cyan; FP: orange; FN: dashed magenta',fontsize=10)
    export(fig,'02_local_details')
    f=plan['representative_frames'][1];frame=e.frame(f)
    fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,name in zip(axs,NAMES[1:]):
        ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));ws=protocol['schemes'][name]
        for w in ws:ax.add_patch(Rectangle((w['x'],w['y']),w['valid_w'],w['valid_h'],facecolor='#0072B2',alpha=.045,edgecolor='none'))
        for w in ws:ax.add_patch(Rectangle((w['x'],w['y']),w['valid_w'],w['valid_h'],fill=False,edgecolor='#00BFFF',linewidth=.45,alpha=.8))
        ax.contour(e.roi.mask,levels=[127],colors=['#FFCC00'],linewidths=.8);ax.set_axis_off();ax.set_title(f'{name} | {len(ws)} ROI-intersecting windows')
    export(fig,'03_window_layout')
    # Error-selected examples are disclosed separately from preselected representative frames.
    fail=sorted(frames,key=lambda f:(-len(audit[f]['L1600_R20']['fn']),f))[0]
    fj=audit[fail]['L1600_R20']['fn'][0]
    # Boundary example chosen by smallest distance of a GT center to any selected tile edge.
    candidates=[]
    for f in plan['representative_frames']:
        for j,d in enumerate(gt[f]):
            x,y=d['xywhr'][:2]; distances=[]
            for w in protocol['schemes']['L1600_R20']:
                if w['y']<=y<=w['y']+w['valid_h']:distances.extend([abs(x-w['x']),abs(x-w['x']-w['valid_w'])])
                if w['x']<=x<=w['x']+w['valid_w']:distances.extend([abs(y-w['y']),abs(y-w['y']-w['valid_h'])])
            candidates.append((min(distances),f,j))
    _,bf,bj=min(candidates)
    cases=[(local[0][0],local[0][1],'Small target'),(bf,bj,'Near tile boundary'),(fail,fj,'Selected configuration FN')]
    fig,axs=plt.subplots(3,3,figsize=(10,7),constrained_layout=True)
    for i,(f,j,reason) in enumerate(cases):
        frame=e.frame(f);crop=crop_for(f,j)
        for col,name in enumerate([None]+NAMES[1:]):panel(axs[i,col],frame,f,name,crop,title=f'{reason} | frame {f}\n'+('Human GT' if name is None else name))
    fig.suptitle('Illustrative cases selected by stated rules; not estimates of error frequency',fontsize=10)
    export(fig,'04_difficult_cases')
    save(OUT/'figure_manifest.json',{'representative_frames':plan['representative_frames'],'local_crops':[{'frame':f,'gt_index':j,'crop':crop_for(f,j)} for f,j,_ in local], 'cases':[{'frame':f,'gt_index':j,'reason':s,'crop':crop_for(f,j)} for f,j,s in cases],'colors':{'TP':'cyan solid','FP':'orange solid','FN':'magenta dashed','GT':'cyan dashed'}})
    lines=['# 3.3.6 图像切分可视化实验','', '100帧相同验证集；相同模型、640网络输入、conf=0.3、ROI、完整后处理。整图batch=1，切片batch=8。三组交错执行，每帧重复3次。当前1600+20%来自原对数评分规则，不是尚未执行的归一化规则。','', '|方案|P/%|R/%|F1/%|TP|FP|FN|ms/原图|原图/s|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['scheme']}|{100*r['P']:.3f}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['TP']}|{r['FP']}|{r['FN']}|{r['mean_ms']:.3f}|{r['fps']:.3f}|")
    lines+=['','指标为同类别旋转IoU≥0.5下P/R/F1，非mAP。耗时排除解码、GT匹配、保存和跟踪；本次三组测速可相互比较，不拼接历史耗时。', '', '图01：预先固定三个时间段内的代表帧，展示同帧最终检测。图02：相同代表帧的局部细节，优先选整图遗漏而1600检出的最小目标，属于定向案例。图03：同帧ROI及实际窗口布局。图04：定向选择小目标、边界目标及1600漏检案例，不代表错误出现频率。','', '蓝色实线为TP，橙色实线为FP，洋红虚线为FN；人工标注列为蓝色虚线。所有图使用相同原始像素，无图像增强。局部裁剪坐标、目标索引及帧号见figure_manifest.json。','', '后处理对所有方案统一启用。边界恢复不能单独归因于切片或NMM，本实验不估计后处理模块独立收益。验证帧在前期研究中已查看，不是新的盲测集。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print('DONE',flush=True)

if __name__=='__main__':main()
