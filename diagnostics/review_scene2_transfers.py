import json,sys,html
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,pandas as pd
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI

root=Path('outputs/scene2_0193_five_segments_entry80/segment1_0_45')
out=root/'transfer_review';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());w,h=p['video_size']
gt=load_gt(p['stop_frame_exclusive'],ROI(p['detector']['roi'],w,h),p['gt'])
cap=cv2.VideoCapture(p['video']);result={};rows=[]
for name in ['E_short_recovery','F_full_recovery']:
    ev=pd.read_csv(root/f'{name}_mot_events.csv')
    matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
    records={r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())}
    rec=json.loads((root/f'{name}_recovery_events.json').read_text())
    result[name]=[]
    for i,e in enumerate(ev[ev.Type=='TRANSFER'].itertuples(),1):
        f,tid,gid=int(e.FrameId),int(e.HId),int(e.OId)
        hist=matches[(matches.HId==tid)&(matches.FrameId<f)]
        old=int(hist.iloc[-1].OId) if len(hist) else None
        prev=int(hist.iloc[-1].FrameId) if len(hist) else max(0,f-1)
        recovery=[x for x in rec if x['type']=='recovered' and x['id']==tid and x['frame']<=f]
        near=recovery[-1] if recovery else None
        ids=[old,gid];frames=[prev,f,min(f+10,p['stop_frame_exclusive']-1)]
        centers=[g['xywhr'][:2] for fr in frames for g in gt[fr] if g['id'] in ids]
        c=np.array(centers);lo=np.maximum(0,np.floor(c.min(0)-350)).astype(int);hi=np.minimum([w,h],np.ceil(c.max(0)+350)).astype(int)
        panels=[]
        for fr in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,fr);ok,img=cap.read();assert ok
            crop=img[lo[1]:hi[1],lo[0]:hi[0]].copy()
            for g in gt[fr]:
                if g['id'] not in ids:continue
                pts=np.int32(poly(g['xywhr'])-lo);cv2.polylines(crop,[pts],True,(0,255,0),3)
                cv2.putText(crop,f'GT{g["id"]}',tuple(pts[0]+[0,-8]),0,.85,(0,0,0),5)
                cv2.putText(crop,f'GT{g["id"]}',tuple(pts[0]+[0,-8]),0,.85,(0,255,0),2)
            for t in records[fr]['tracks']:
                if int(t[5])!=tid:continue
                pts=np.int32(poly(t[:5])-lo);cv2.polylines(crop,[pts],True,(0,0,255),2)
                cv2.putText(crop,f'P{tid}',tuple(pts[2]+[0,22]),0,.8,(0,0,255),2)
            scale=min(960/crop.shape[1],680/crop.shape[0]);im=cv2.resize(crop,None,fx=scale,fy=scale)
            panel=np.zeros((750,960,3),np.uint8);panel[70:70+im.shape[0],:im.shape[1]]=im
            cv2.putText(panel,f'{name} #{i}: GT{old} -> GT{gid}',(12,26),0,.65,(255,255,255),1)
            cv2.putText(panel,f'frame {fr} / {fr/25:.2f}s; GREEN=GT RED=Pred{tid}',(12,55),0,.6,(255,255,255),1)
            panels.append(panel)
        file=f'{name}_{i:02d}_f{f}_GT{old}_GT{gid}.jpg'
        cv2.imwrite(str(out/file),np.hstack(panels),[cv2.IMWRITE_JPEG_QUALITY,93])
        simultaneous=all(any(g['id']==x for g in gt[f]) for x in ids)
        row=dict(group=name,index=i,frame=f,seconds=f/25,previous_gt=old,gt=gid,pred=tid,previous_match_frame=prev,both_gt_visible_at_transfer=simultaneous,recovery=near,image=file)
        result[name].append(row)
        rows.append(f'<h3>{name} #{i}: {f/25:.2f}s GT{old} → GT{gid}, P{tid}</h3><a href="{file}"><img loading="lazy" src="{file}" style="width:100%"></a>')
        print(name,i,f,old,gid,'both_visible',simultaneous,flush=True)
    del records
(out/'transfers.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
(out/'index.html').write_text('<meta charset="utf-8"><title>Scene2 segment1 TRANSFER</title><h1>第一段 TRANSFER：绿框GT，红框预测；左=上次匹配，中=TRANSFER，右=10帧后</h1>'+''.join(rows),encoding='utf-8')
cap.release()
