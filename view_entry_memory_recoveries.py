import json,cv2,numpy as np,pandas as pd
from pathlib import Path
from run_fragment_ablation_30s import load_gt,poly
from mixed_slice.roi import ROI
root=Path('outputs/segment3_60_90_entry_memory');p=json.loads((root/'protocol.json').read_text());s=json.loads((root/'summary.json').read_text())
roi=ROI(p['detector']['roi'],5120,2700);gt=load_gt(p['stop_frame_exclusive'],roi,p['gt'])
out=root/'event_review';out.mkdir(exist_ok=True);cap=cv2.VideoCapture(p['video'])
for name,audit in s['recovery_audit'].items():
    records={r['frame']:r for r in map(json.loads,(root/f'{name}.jsonl').open())}
    ev=pd.read_csv(root/f'{name}_mot_events.csv');matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
    for e in audit:
        hist=matches[matches.HId==e['id']];prior=hist[hist.FrameId<e['frame']];future=hist[hist.FrameId>=e['frame']]
        frames=[int(prior.iloc[-1].FrameId) if len(prior) else max(1799,e['frame']-30),e['frame'],int(future.iloc[0].FrameId) if len(future) else e['frame']]
        panels=[]
        for f in frames:
            tracks=[t for t in records[f]['tracks'] if int(t[5])==e['id']]
            if not tracks:continue
            t=tracks[0];x,y=map(int,t[:2]);ox=max(0,x-180);oy=max(0,y-120)
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
            crop=img[oy:min(2700,oy+240),ox:min(5120,ox+360)].copy()
            cv2.polylines(crop,[np.int32(poly(t[:5])-[ox,oy])],True,(0,0,255),2)
            for g in gt[f]:
                if g['id'] in [e['previous_gt'],e['next_gt']]:
                    pts=np.int32(poly(g['xywhr'])-[ox,oy]);cv2.polylines(crop,[pts],True,(0,255,0),1)
            canvas=np.zeros((530,720,3),np.uint8);canvas[50:]=cv2.resize(crop,(720,480))
            cv2.putText(canvas,f'{name} frame {f} ID{e["id"]}',(10,20),0,.5,(255,255,255),1)
            cv2.putText(canvas,f'GT {e["previous_gt"]} -> {e["next_gt"]}; red prediction, green GT',(10,42),0,.5,(255,255,255),1)
            panels.append(canvas)
        if panels:cv2.imwrite(str(out/f'{name}_{e["frame"]}.jpg'),np.hstack(panels))
cap.release()
