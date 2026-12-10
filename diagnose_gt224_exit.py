"""Replay frozen fourth-segment detections; inspect exit gate without changing rules."""
import json, types
from pathlib import Path
import cv2, torch, numpy as np
import run_fragment_ablation_30s as common
from mixed_slice.roi import ROI
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.identity_recovery import RecoveryBOTSORT, RecoveryPolicy, VRAIEncoder

root=Path('outputs/segment4_90_120_ablation')
p=json.loads((root/'protocol.json').read_text())
torch.set_num_threads(4);cv2.setNumThreads(4)
adapter=common.source_components().OBBResultsAdapter
roi=ROI(p['detector']['roi'],5120,2700)
args=types.SimpleNamespace(**p['tracker'])
encoder=VRAIEncoder(p['reid'])
names=['E_short_recovery']
trackers={k:RecoveryBOTSORT(args,roi.mask,encoder,RecoveryPolicy(**p['policies'][k])) for k in names}
files={k:(root/f'{k}.jsonl').open() for k in names}
cap=cv2.VideoCapture(p['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,p['start_frame'])
audit=[];mismatches=[];target_id=None
for f in range(p['start_frame'],3545):
    ok,img=cap.read();assert ok
    records={k:json.loads(next(v)) for k,v in files.items()}
    shift=(f-p['start_frame'])%len(names)
    for k in names[shift:]+names[:shift]:
        t=trackers[k]
        output=t.update(adapter(records[k]['detections']),img=img)
        if k=='E_short_recovery' and f>=3495:
            actual=[x.tolist() for x in output if roi.contains({'xywhr':x[:5]})]
            # Single-arm replay has different numeric IDs; geometry must still agree.
            aa=np.array(sorted(actual,key=lambda x:tuple(x[:2])))
            bb=np.array(sorted(records[k]['tracks'],key=lambda x:tuple(x[:2])))
            if aa.shape!=bb.shape or not np.allclose(aa[:,:5],bb[:,:5],atol=1e-3):mismatches.append(f)
            saved=next((x for x in records[k]['tracks'] if int(x[5])==701),None)
            if target_id is None and saved is not None:
                nearest=min(actual,key=lambda x:np.linalg.norm(np.array(x[:2])-saved[:2]))
                assert np.linalg.norm(np.array(nearest[:2])-saved[:2])<.01
                target_id=int(nearest[5])
            for tr in [*t.tracked_stracks,*t.lost_stracks]:
                if tr.track_id!=target_id:continue
                m=tr.last_observed_mean;proj=m[:2]+t.policy.exit_projection_frames*m[4:6]
                audit.append(dict(frame=f,state=int(tr.state),last_observed_frame=tr.last_observed_frame+p['start_frame']-1,
                    mean=m.tolist(),projected=proj.tolist(),in_portal=t.in_portal(m[:2]),exiting=bool(t.exiting(tr)),
                    current_mean=tr.mean.tolist()))
    if (f-p['start_frame'])%100==0:print(f,flush=True)
events=[dict(e,frame=e['frame']+p['start_frame']) for e in trackers['E_short_recovery'].events
        if e['frame']+p['start_frame']==3544]
out=root/'gt224_exit_diagnosis.json'
out.write_text(json.dumps(dict(original_id=701,replay_id=target_id,audit=audit,events=events,replay_mismatches=mismatches),indent=2))
print('SAVED',out,flush=True)
cap.release()
