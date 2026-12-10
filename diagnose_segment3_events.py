import json,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np,pandas as pd
from run_fragment_ablation_30s import load_gt,ious,poly,save
from mixed_slice.roi import ROI
root=Path('outputs/segment3_60_90_ablation');out=root/'identity_review';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());roi=ROI(p['detector']['roi'],5120,2700)
gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
records={r['frame']:r for r in map(json.loads,(root/'C_ios_area.jsonl').open())}
ev=pd.read_csv(root/'C_ios_area_mot_events.csv');matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
distance=cv2.distanceTransform(np.pad((roi.mask>0).astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
cap=cv2.VideoCapture(p['video']);details=[]
for row in ev[ev.Type.isin(['TRANSFER','SWITCH'])].itertuples():
    f,gid,tid=int(row.FrameId),int(row.OId),int(row.HId)
    hist=matches[(matches.HId==tid)&(matches.FrameId<f)]
    targethist=matches[(matches.OId==gid)&(matches.FrameId<f)]
    prevgt=None if hist.empty else int(hist.iloc[-1].OId)
    prevframe=None if hist.empty else int(hist.iloc[-1].FrameId)
    oldid=None if targethist.empty else int(targethist.iloc[-1].HId)
    oldframe=None if targethist.empty else int(targethist.iloc[-1].FrameId)
    appearances=[ff for ff,r in records.items() if ff<=f and any(int(t[5])==tid for t in r['tracks'])]
    first=min(appearances)
    firstbox=next(t for t in records[first]['tracks'] if int(t[5])==tid)
    x,y=map(int,firstbox[:2]);bd=float(distance[y,x]) if 0<=x<5120 and 0<=y<2700 else 0
    seq=[]
    for ff in range(max(p['start_frame'],f-8),f+2):
        tracks=[t for t in records[ff]['tracks'] if int(t[5]) in [tid,oldid]]
        seq.append(dict(frame=ff,tracks=tracks))
    d=dict(type=row.Type,frame=f,seconds=f/p['fps'],gt=gid,id=tid,previous_gt_for_id=prevgt,
        previous_gt_match_frame=prevframe,previous_id_for_gt=oldid,previous_id_match_frame=oldframe,
        id_first_output_frame=first,id_first_output_boundary_distance=bd,near_event=seq)
    if prevframe is not None:
        d['prediction_gap_frames_since_previous_gt_match']=[ff for ff in range(prevframe,f+1) if not any(int(t[5])==tid for t in records[ff]['tracks'])]
    birth_dets=[]
    if row.Type=='SWITCH':
        for ff in range(f-2,f+1):
            ds=records[ff]['detections'];sim=ious([firstbox[:5]],[x['xywhr'] for x in ds])[0]
            j=int(sim.argmax());b=ds[j]['xywhr'];xx,yy=map(int,b[:2])
            birth_dets.append(dict(frame=ff,confidence=ds[j]['conf'],iou_to_first_output=float(sim[j]),boundary_distance=float(distance[yy,xx])))
        d['near_birth_detections']=birth_dets
    frames=sorted(set([max(p['start_frame'],f-12),prevframe or oldframe or f,f,min(f+12,p['stop_frame_exclusive']-1)]))
    centers=[t[:2] for ff in frames for t in records[ff]['tracks'] if int(t[5]) in [tid,oldid]]
    centers += [g['xywhr'][:2] for ff in frames for g in gt[ff] if g['id'] in [gid,prevgt]]
    pts=np.array(centers);lo=np.maximum(0,np.floor(pts.min(0)-130)).astype(int);hi=np.minimum([5120,2700],np.ceil(pts.max(0)+130)).astype(int)
    panels=[]
    for ff in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,ff);ok,img=cap.read();assert ok
        crop=img[lo[1]:hi[1],lo[0]:hi[0]].copy()
        for g in gt[ff]:
            if g['id'] not in [gid,prevgt]:continue
            pts=np.int32(poly(g['xywhr'])-lo);cv2.polylines(crop,[pts],True,(0,255,0),2)
            cv2.putText(crop,f'GT{g["id"]}',tuple(pts[0]),0,.5,(0,255,0),1)
        for t in records[ff]['tracks']:
            if int(t[5]) not in [tid,oldid]:continue
            pts=np.int32(poly(t[:5])-lo);cv2.polylines(crop,[pts],True,(0,0,255),2)
            cv2.putText(crop,f'ID{int(t[5])}',tuple(pts[2]),0,.5,(0,0,255),1)
        scale=min(640/crop.shape[1],400/crop.shape[0]);im=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
        panel=np.zeros((450,640,3),np.uint8);panel[50:50+im.shape[0],:im.shape[1]]=im
        cv2.putText(panel,f'{row.Type} {f} | frame {ff} / {ff/p["fps"]:.2f}s',(8,22),0,.5,(255,255,255),1)
        cv2.putText(panel,'GREEN GT; RED predicted ID',(8,43),0,.5,(255,255,255),1);panels.append(panel)
    path=out/f'{row.Type}_{f}.jpg';cv2.imwrite(str(path),np.hstack(panels));d['image']=str(path)
    details.append(d)
cap.release();save(out/'details.json',details)
lines=['# 第三段身份事件核查','',
    '红框为预测轨迹，绿框为GT。依据保存的轨迹、GT及原视频裁剪检查，没有修改GT或跟踪参数。','',
    '|类型|秒|GT变化/目标|预测ID|对比图|','|---|---:|---|---:|---|']
for d in details:
    target=f"{d['previous_gt_for_id']} → {d['gt']}" if d['type']=='TRANSFER' else str(d['gt'])
    lines.append(f"|{d['type']}|{d['seconds']:.3f}|{target}|{d['id']}|[查看]({Path(d['image']).name})|")
lines+=['','4次TRANSFER的抽帧画面均显示同一外观、同一道路位置的车辆延续，疑似GT身份分段；部分旧GT框还有缩短现象。这是视觉核查判断，未据此自动修订GT。详见details.json的预测连续性记录。','',
    '第三段恢复日志中candidate、recovered、internal_deferred均为0。按当前执行路径，ReID特征提取/相似度计算后才记录candidate，因此本段没有调用恢复用ReID比较，并非相似度过低导致拒绝。','',
    '两次IDSW对应GT505（61.895秒）和GT524（88.589秒），首次新ID输出位置距ROI边界分别54和33像素，均在60像素入口带内。近建轨帧的检测边界距离见details.json。当前代码把整个ROI边界带视为入口，跳过这些检测的身份恢复并允许新建ID；树木遮挡后重新出现的旧车也会被此规则放行。','',
    '改进方向：将实际入口单独标注为入口区域，或对边界带内的未匹配检测先尝试严格的旧ID恢复、失败后再允许新建ID。正常IoU匹配仍保持优先，ReID仅在其结束后使用。本次只做诊断，尚未实施改动或启动新消融实验。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps([{k:v for k,v in d.items() if k!='near_event'} for d in details],indent=2))
