"""Audit completed calibration and GT77 after selection is frozen."""
import sys
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
from evaluate_slicing_gt import torch
import cv2
import numpy as np
from mixed_slice.core import read,save
from mixed_slice.engine import Engine
from audit_slicing_detection_errors import matrix
from run_fragment_ablation_30s import load_gt
import fragment_ablation as ab

OUT=ROOT/'outputs/scene2_0193_roi_v2_soft085_lambda04_20261209'

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');selected=s['selected']
    expected=actual=repeats=0
    for split in ['calibration','validation']:
        for f in p['samples'][split]:
            for name in p['schemes']:
                expected+=1
                entry=read(OUT/split/'frames'/f'{f:06d}_{name}.json')
                assert entry['frame']==f and len(entry['seconds'])==3
                assert all(t>0 for t in entry['seconds'])
                actual+=1;repeats+=len(entry['seconds'])
    assert actual==4800 and repeats==14400
    audit=dict(expected_records=expected,actual_records=actual,actual_timing_repeats=repeats,
        disjoint_samples=not bool(set(p['samples']['calibration'])&set(p['samples']['validation'])),
        score_gap=s['calibration_ranking'][0]['score']-s['calibration_ranking'][1]['score'])
    save(OUT/'audit.json',audit)
    torch.set_num_threads(4);e=Engine(p['config'],OUT/'engine')
    gt=load_gt(e.count,e.roi,OUT/'inputs/mota02.xml')
    frames=list(range(10))+[300,600,615,634,800,900,963]
    names=list(dict.fromkeys(['L1600_R20','L1440_R15',selected,'L640_R25']))
    rows=[];tiles=[];directory=OUT/'gt77_diagnostic';directory.mkdir(exist_ok=True)
    e.warmup()
    def draw(im,b,color):
        pts=cv2.boxPoints(((float(b[0]),float(b[1])),(float(b[2]),float(b[3])),float(np.degrees(b[4]))))
        cv2.polylines(im,[pts.astype(np.int32)],True,color,2,cv2.LINE_AA)
    def text(im,t,pos,col=(255,255,255)):
        cv2.putText(im,t,pos,cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(im,t,pos,cv2.FONT_HERSHEY_SIMPLEX,.55,col,1,cv2.LINE_AA)
    for f in frames:
        frame=e.frame(f);g=next(g for g in gt[f] if g['id']==77);b=g['xywhr'];cells=[]
        for name in names:
            path=directory/f'{f:06d}_{name}.json'
            if path.exists():record=read(path)
            else:
                raw=e.raw(f,frame,p['schemes'][name],cached=False)
                full=e.fuse(raw)
                filtered=[d for d in raw if min(d['xywhr'][2:4])>=20 and e.roi.contains(d)]
                simple,_=ab.apply(filtered,'C_ios_area',e.width,e.height)
                for d in simple:d['xywhr']=np.asarray(d['xywhr']).tolist()
                record=dict(frame=f,scheme=name,full=full,C_ios_area=simple)
                save(path,record)
            for mode in ['full','C_ios_area']:
                ds=record[mode];m=matrix([g],ds)[0]
                ids=[j for j,d in enumerate(ds) if d['cls']==g['cls'] and m[j]>=.5]
                j=max(ids,key=lambda j:m[j]) if ids else None
                rows.append(dict(frame=f,scheme=name,mode=mode,conf=None if j is None else ds[j]['conf'],
                    iou=None if j is None else float(m[j]),meets_birth_threshold=j is not None and ds[j]['conf']>=.7))
            if f in [0,9,615,634,800,963]:
                ann=frame.copy()
                for d in record['full']:draw(ann,d['xywhr'],(0,165,255))
                draw(ann,b,(50,240,50))
                x=max(0,min(e.width-320,round(b[0])-160));y=max(0,min(e.height-240,round(b[1])-120))
                cell=np.zeros((420,480,3),np.uint8)
                cell[30:390]=cv2.resize(ann[y:y+240,x:x+320],(480,360))
                text(cell,f'{name} | frame {f}',(8,20))
                row=rows[-2];msg='GT77: no matched detection' if row['conf'] is None else f"GT77 conf={row['conf']:.3f}"
                text(cell,msg,(8,412));cells.append(cell)
        if cells:tiles.append(np.hstack(cells))
    if tiles:cv2.imwrite(str(directory/'GT77_selected_vs_old.jpg'),np.vstack(tiles))
    save(directory/'comparison.json',rows)
    counts=[]
    for name in names:
        for mode in ['full','C_ios_area']:
            rs=[r for r in rows if r['scheme']==name and r['mode']==mode and r['frame']<10]
            counts.append(dict(scheme=name,mode=mode,startup_detection_frames=sum(r['conf'] is not None for r in rs),
                startup_birth_eligible_frames=sum(r['meets_birth_threshold'] for r in rs),total_frames=len(rs)))
    save(directory/'startup_summary.json',counts)
    report=OUT/'REPORT.md'
    with report.open('a',encoding='utf-8') as fh:
        fh.write('\n\n完整性检查：4800份逐帧记录，14400次计时；标定和验证无帧交集。\n')
        fh.write('\nGT77诊断在选择冻结后执行，不用于重新选择。下表为启动0–9帧检测命中数及达到0.7的帧数，不等同实际建轨成功率。\n\n')
        fh.write('|配置|后处理|检出帧数/10|达到0.7帧数/10|\n|---|---|---:|---:|\n')
        for r in counts:fh.write(f"|{r['scheme']}|{r['mode']}|{r['startup_detection_frames']}|{r['startup_birth_eligible_frames']}|\n")
    e.cap.release();print('AUDIT',audit,flush=True);print('STARTUP',counts,flush=True)

if __name__=='__main__':main()
