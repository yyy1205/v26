"""Entry80/exit60 replay from unchanged new-ROI detections, evaluated with GT v6."""
import json,types,hashlib,shutil,time
from pathlib import Path
from dataclasses import asdict
import cv2,numpy as np,torch,motmetrics as mm
import run_fragment_ablation_30s as common
from mixed_slice.roi import ROI
from ultralytics.trackers.identity_recovery import RecoveryBOTSORT,RecoveryPolicy,VRAIEncoder

src=Path('outputs/segment4_90_120_new_roi');out=Path('outputs/segment4_90_120_entry80')
out.mkdir(exist_ok=True);assert not (out/'summary.json').exists()
p=json.loads((src/'protocol.json').read_text());p['gt']=str(src/'corrected_gt_v6/mota_corrected_v6.xml')
p['gt_sha256']=hashlib.sha256(Path(p['gt']).read_bytes()).hexdigest()
torch.set_num_threads(4);cv2.setNumThreads(4)
roi=ROI(p['detector']['roi'],5120,2700);gt=common.load_gt(p['stop_frame_exclusive'],roi,p['gt'])
adapter=common.source_components().OBBResultsAdapter;encoder=VRAIEncoder(p['reid'])
names=['E_short_recovery','F_full_recovery'];trackers={}
for name in names:
    policy=RecoveryPolicy(**dict(p['policies'][name],entry_boundary_px=80.))
    assert policy.boundary_px==60
    trackers[name]=RecoveryBOTSORT(types.SimpleNamespace(**p['tracker']),roi.mask,encoder,policy)
    p['policies'][name]=asdict(policy)
p.update(replay_source=str(src),replay_note='Only entry band changed to80; exit60. A-D frozen; E/F replay frozen detections.',gt_observations=sum(len(gt[f]) for f in range(p['start_frame'],p['stop_frame_exclusive'])))
p['source_hashes']['ultralytics/trackers/identity_recovery.py']=hashlib.sha256(Path('ultralytics/trackers/identity_recovery.py').read_bytes()).hexdigest()
common.save(out/'protocol.json',p);shutil.copy2(src/'roi_snapshot.json',out/'roi_snapshot.json')
old=json.loads((src/'corrected_gt_v6/summary.json').read_text())['results']['new_roi']
results={k:old[k] for k in list(p['variants'])[:4]}
for k in results:
    shutil.copy2(src/f'{k}.jsonl',out/f'{k}.jsonl')
    shutil.copy2(src/'corrected_gt_v6/new_roi'/f'{k}_mot_events.csv',out/f'{k}_mot_events.csv')
acc={k:mm.MOTAccumulator(auto_id=False) for k in names};files={k:(out/f'{k}.jsonl').open('w') for k in names}
cap=cv2.VideoCapture(p['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,p['start_frame']);begun=time.time()
for line in (src/'C_ios_area.jsonl').open():
    row=json.loads(line);f=row['frame'];ok,img=cap.read();assert ok
    for k in names:
        ts=trackers[k].update(adapter(row['detections']),img=img)
        ts=[t.tolist() for t in ts if roi.contains({'xywhr':t[:5]})];g=gt[f]
        sim=common.ious([x['xywhr'] for x in g],[t[:5] for t in ts]);dist=1-sim;dist[sim<.5]=np.nan
        acc[k].update([x['id'] for x in g],[int(t[5]) for t in ts],dist,frameid=f)
        files[k].write(json.dumps(dict(row,tracks=ts))+'\n')
    if (f-p['start_frame'])%100==0:print(f,round(time.time()-begun,1),flush=True)
cap.release();mh=mm.metrics.create()
for k in names:
    files[k].close();a=acc[k]
    m=mh.compute(a,metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses'],name=k).iloc[0].to_dict()
    m['num_transfers']=int((a.events.Type=='TRANSFER').sum());results[k]=m
    a.events.to_csv(out/f'{k}_mot_events.csv')
    common.save(out/f'{k}_recovery_events.json',[dict(e,frame=e['frame']+p['start_frame']) for e in trackers[k].events])
common.save(out/'summary.json',dict(frames=p['frames'],results=results))
print('COMPLETED',json.dumps(results),flush=True)
