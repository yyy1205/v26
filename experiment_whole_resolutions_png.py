# -*- coding: utf-8 -*-
"""Whole-image resolution controls and separate original-resolution annotated PNGs."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
from evaluate_slicing_gt import torch, load_gt, match
from mixed_slice.engine import Engine
from mixed_slice.core import read,save,detection,points
from audit_slicing_detection_errors import matrix,human_pairs

OUT=Path('outputs/whole_resolution_slicing_png_20261206')
SOURCE=Path('outputs/slicing_visualization_20261204')
ARMS=['whole640','whole960','whole1280','slice1600_r20_full']
LABELS={'whole640':'Whole image | input 640','whole960':'Whole image | input 960','whole1280':'Whole image | input 1280','slice1600_r20_full':'Slices 1600 / overlap 20% | input 640 | full postprocessing'}

def dashed(im,poly,color):
    p=np.asarray(poly,float)
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        length=np.linalg.norm(b-a)
        for t in np.arange(0,length,12):
            u=a+(b-a)*t/max(length,1);v=a+(b-a)*min(t+7,length)/max(length,1)
            cv2.line(im,tuple(np.rint(u).astype(int)),tuple(np.rint(v).astype(int)),color,3,cv2.LINE_AA)

def display_roi_polygons(roi):
    h,w=roi.mask.shape;result=[]
    for poly in roi.polygons:
        pp=np.asarray(poly['pts'],np.int32).copy()
        pp[pp[:,0]>=w-32,0]=w-1
        pp[pp[:,1]>=h-24,1]=h-1
        result.append({'mode':poly['mode'],'pts':pp.tolist()})
    return result

def render(frame,pred,target,pairs,f,name,roi=None,title_override=None):
    im=frame.copy();matched=set(pairs.values());fp=[i for i in range(len(pred)) if i not in pairs];fn=[j for j in range(len(target)) if j not in matched]
    if roi is not None:
        # Display-only extension of the marked right/bottom ROI endpoints.
        # Evaluation continues to use the original, unchanged ROI mask.
        for poly in display_roi_polygons(roi):
            color=(0,220,255) if poly['mode']==1 else (255,140,0)
            cv2.polylines(im,[np.asarray(poly['pts'],np.int32)],True,color,8,cv2.LINE_AA)
    # TP green; FP orange, FN magenta dashed. Text tags distinguish errors without color alone.
    for i,d in enumerate(pred):
        pp=np.rint(points(d['xywhr'])).astype(np.int32);bad=i in fp;color=(0,150,255) if bad else (70,230,70)
        cv2.polylines(im,[pp],True,color,3,cv2.LINE_AA)
    for j in fn:
        pp=np.asarray(points(target[j]['xywhr']));dashed(im,pp,(255,60,220))
    # Label one densest 300px-radius neighborhood per error type; retain every box.
    for tag,ds,color in [('FP',[pred[i] for i in fp],(0,150,255)),('FN',[target[j] for j in fn],(255,60,220))]:
        if not ds:continue
        centers=np.array([d['xywhr'][:2] for d in ds]);counts=(np.linalg.norm(centers[:,None]-centers[None,:],axis=2)<=300).sum(1)
        center=centers[int(np.argmax(counts))];x,y=map(int,center)
        tx=int(np.clip(x+110,20,im.shape[1]-280));ty=int(np.clip(y-120,130,im.shape[0]-40))
        cv2.arrowedLine(im,(tx+35,ty+15),(x,y),color,4,cv2.LINE_AA,tipLength=.12)
        cv2.putText(im,tag,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,4.5,(20,20,20),12,cv2.LINE_AA)
        cv2.putText(im,tag,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,4.5,color,7,cv2.LINE_AA)
    # Compact multiline legend; rectangle width follows text instead of spanning the image.
    title=f'Whole {name[5:]}' if name.startswith('whole') else 'Slice 1600/20%'
    if title_override is not None:title=title_override
    lines=[title,f'TP{len(pairs)} FP{len(fp)} FN{len(fn)}','TP  FP  FN','ROI: IN  OUT']
    font=cv2.FONT_HERSHEY_SIMPLEX;scale=4.0;thickness=6
    width=max(cv2.getTextSize(t,font,scale,thickness)[0][0] for t in lines)+48
    cv2.rectangle(im,(15,15),(15+width,515),(25,25,25),-1)
    for k,line in enumerate(lines[:2]):cv2.putText(im,line,(39,120+120*k),font,scale,(245,245,245),thickness,cv2.LINE_AA)
    x=39
    for word,color in [('TP',(70,230,70)),('FP',(0,150,255)),('FN',(255,60,220))]:
        cv2.putText(im,word,(x,360),font,scale,color,thickness,cv2.LINE_AA)
        x+=cv2.getTextSize(word+'  ',font,scale,thickness)[0][0]
    x=39
    for word,color in [('ROI:',(245,245,245)),('IN',(0,220,255)),('OUT',(255,140,0))]:
        cv2.putText(im,word,(x,480),font,scale,color,thickness,cv2.LINE_AA)
        x+=cv2.getTextSize(word+' ',font,scale,thickness)[0][0]
    return im

def main():
    q=read(SOURCE/'protocol.json');frames=q['frames'];cfg=q['config'];representatives=q['representative_frames']
    OUT.mkdir(exist_ok=True)
    plan={'config':cfg,'frames':frames,'representative_frames':representatives,'arms':ARMS,
          'whole_processing':'End-to-end detector decoding, conf0.3 and ROI center filtering only; no application fusion.',
          'slice_processing':'Cached full pipeline: fragmentation, stitching, short-side gate, NMM and suppression, batch8.',
          'evaluation':'Class-consistent exact rotated IoU>=0.5, confidence ordered one-to-one, micro P/R/F1. Not mAP.',
          'claim_limit':'Compares whole-image inference with a sliced full detection pipeline, not isolated slicing or adaptive selection benefit.',
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'exports':'Separate original-resolution PNGs; no panels or montages.'}
    save(OUT/'protocol.json',plan);torch.set_num_threads(4);e=Engine(cfg,OUT/'engine');gt=load_gt(set(frames),e.roi)
    def predict(frame,size):
        c=cfg['inference'];r=e.model.predict([frame],imgsz=size,rect=False,conf=c['confidence'],iou=c['iou'],max_det=c['max_det'],device=c['device'],quantize=32,verbose=False)[0]
        assert tuple(r.orig_shape)==frame.shape[:2]
        raw=[]
        if r.obb is not None:
            assert len(r.obb)<c['max_det']
            for b,cl,co in zip(r.obb.xywhr.cpu().numpy(),r.obb.cls.cpu().numpy(),r.obb.conf.cpu().numpy()):
                d=detection(b,cl,co,['whole'])
                if e.roi.contains(d):raw.append(d)
        return sorted(raw,key=lambda d:-d['conf'])
    first=e.frame(frames[0])
    for size in [640,960,1280]:predict(first,size)
    entries={n:[] for n in ARMS};manifest=[]
    for k,f in enumerate(frames):
        frame=e.frame(f)
        for name in ARMS:
            path=OUT/'frames'/f'{f:06d}_{name}.json'
            if path.exists():row=read(path)
            else:
                if name==ARMS[-1]:pred=read(SOURCE/'frames'/f'{f:06d}_L1600_R20.json')['predictions']
                else:pred=predict(frame,int(name[5:]))
                tp=match(pred,gt[f]);row={'frame':f,'predictions':pred,'tp':tp.astype(int).tolist(),'gt_count':len(gt[f])};save(path,row)
            entries[name].append(row)
            if f in representatives:
                pred=row['predictions'];pairs=human_pairs(pred,gt[f],matrix(pred,gt[f]));assert len(pairs)==sum(t[0] for t in row['tp'])
                im=render(frame,pred,gt[f],pairs,f,name,e.roi);folder=OUT/'png'/f'frame_{f:06d}';folder.mkdir(parents=True,exist_ok=True)
                filename=folder/(name+'.png');assert cv2.imwrite(str(filename),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
                manifest.append({'frame':f,'scheme':name,'file':str(filename),'width':im.shape[1],'height':im.shape[0],'TP':len(pairs),'FP':len(pred)-len(pairs),'FN':len(gt[f])-len(pairs)})
        if k%10==0 or k==99:print(f'Completed {k+1}/100',flush=True)
        save(OUT/'progress.json',{'done':k+1,'total':100})
    rows=[]
    for name,items in entries.items():
        tp=sum(sum(t[0] for t in r['tp']) for r in items);n=sum(len(r['predictions']) for r in items);ng=sum(r['gt_count'] for r in items);p=tp/n if n else None;rec=tp/ng
        rows.append(dict(scheme=name,TP=tp,FP=n-tp,FN=ng-tp,P=p,R=rec,F1=2*tp/(n+ng),GT=ng))
    save(OUT/'summary.json',rows);save(OUT/'png_manifest.json',manifest)
    lines=['# 整图输入尺寸与切片检测对照','', '相同100帧验证集、模型、conf=0.3与ROI。整图分别输入640/960/1280，保留检测头解码与ROI过滤。切片使用1600、20%重叠、网络输入640、batch8及完整后处理缓存。','', '|方案|P/%|R/%|F1/%|TP|FP|FN|','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        p='—' if r['P'] is None else f"{100*r['P']:.3f}"
        lines.append(f"|{r['scheme']}|{p}|{100*r['R']:.3f}|{100*r['F1']:.3f}|{r['TP']}|{r['FP']}|{r['FN']}|")
    lines+=['','每帧每方案单独保存5120×2700 PNG。绿色实线TP，橙色实线+FP表示误检（包括定位/类别错误等未匹配预测），洋红虚线+FN表示漏检。仅在ROI内评价。图上的FN来自人工标注，不是模型预测框。','', '代表帧固定为635、1741、3030，各4张，共12张；未按检测效果重新选择图片。原图像素不做增强，顶部图例为叠加标注。','', '该对照验证当前场景和模型下切片完整检测流程相对整图推理的表现；由于切片组还启用了完整后处理，不能将全部收益归因于切片本身，也不能据此单独证明自适应参数选择的收益。评价是固定置信度P/R/F1，不是mAP；当前验证集已用于前期开发。']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');e.cap.release();print(rows,flush=True);print('DONE',flush=True)

if __name__=='__main__':main()
