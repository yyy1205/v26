"""Frozen C-area/8D replay: baseline vs post-association dormant-pool recovery."""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse,ast,json,time,hashlib,types
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch,motmetrics as mm
from run_fragment_ablation_30s import load_gt,ious
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.identity_recovery import RecoveryBOTSORT,VRAIEncoder,RecoveryPolicy
from mixed_slice.roi import ROI
from dataclasses import asdict

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned'
WEIGHT=Path(r'D:\deep-person-reid-master\scripts\log\osnet_ain_x1_0_vrai_softmax_cosinelr\model\model.pth.tar-100')

def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=900);args=ap.parse_args()
    out=ROOT/'outputs'/('identity_recovery_slim1600r20_8d' if args.limit==900 else 'identity_recovery_slim1600r20_8d_smoke')
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(4)
    protocol=json.loads((SOURCE/'protocol.json').read_text());n=min(args.limit,protocol['frames'])
    roi=ROI(dict(path=protocol['roi'],mode='filter_only',feather=51,blur_kernel=101),protocol['width'],protocol['height'])
    gt=load_gt(n,roi)
    source=(ROOT/'tracktworoi.py').read_text(encoding='utf-8-sig');tree=ast.parse(source)
    namespace={'np':np,'cv2':cv2}
    exec(compile(ast.Module(body=[t for t in tree.body if isinstance(t,ast.ClassDef) and t.name=='OBBResultsAdapter'],type_ignores=[]),'adapter','exec'),namespace)
    Adapter=namespace['OBBResultsAdapter']
    encoder=VRAIEncoder(WEIGHT);policy=RecoveryPolicy()
    settings=types.SimpleNamespace(**protocol['tracker_args'])
    trackers={'baseline':BOTSORT(settings),'recovery':RecoveryBOTSORT(settings,roi.mask,encoder,policy)}
    save(out/'protocol.json',dict(source=str(SOURCE),frames=n,detector=protocol['model'],
        detection_variant='C_ios_area',tracker=vars(settings),recovery_policy=asdict(policy),
        reid=str(WEIGHT),reid_sha256=hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['run_identity_recovery_eval.py','ultralytics/trackers/identity_recovery.py']},
        limits=['ROI boundary band is a portal approximation, not manually annotated entrances/exits.',
                'Internal unresolved detections are deferred without a new ID; their misses count normally.',
                'No GT enters tracking or recovery. No retroactive filling. Dormant retention is unlimited within this run.',
                'Same 30-second development clip; not independent validation.']))
    acc={k:mm.MOTAccumulator(auto_id=True) for k in trackers};elapsed=Counter();id_map={};equal=True
    cap=cv2.VideoCapture(protocol['video']);files={k:(out/f'{k}.jsonl').open('w') for k in trackers}
    start=time.perf_counter()
    try:
        for f,line in enumerate((SOURCE/'C_ios_area.jsonl').open()):
            if f>=n:break
            r=json.loads(line);assert r['frame']==f
            ok,img=cap.read();assert ok
            for name,tracker in trackers.items():
                ts=time.perf_counter();tracks=tracker.update(Adapter(r['detections']),img=img)
                elapsed[name]+=time.perf_counter()-ts
                tracks=[t for t in tracks if roi.contains({'xywhr':t[:5]})]
                if name=='baseline':
                    # Baseline must reproduce every old output (IDs may differ by allocation order).
                    old=sorted(r['tracks'],key=lambda t:t[-1]);new=sorted(tracks,key=lambda t:t[-1])
                    if len(old)!=len(new):equal=False
                    else:
                        for a,b in zip(old,new):
                            if not np.allclose(np.r_[a[:5],a[6:]],np.r_[b[:5],b[6:]],atol=1e-4):equal=False
                            oid,nid=int(a[5]),int(b[5])
                            if oid in id_map and id_map[oid]!=nid:equal=False
                            id_map[oid]=nid
                g=gt[f];sim=ious([t['xywhr'] for t in g],[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
                acc[name].update([t['id'] for t in g],[int(t[5]) for t in tracks],dist)
                files[name].write(json.dumps(dict(frame=f,tracks=[t.tolist() for t in tracks]))+'\n')
            if f%30==0:
                save(out/'progress.json',dict(done=f+1,total=n,seconds=time.perf_counter()-start,
                    events=dict(Counter(e['type'] for e in trackers['recovery'].events)),dormant=len(trackers['recovery'].dormant)))
                print(f'{f+1}/{n} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        results={};mh=mm.metrics.create()
        for name,a in acc.items():
            results[name]=mh.compute(a,metrics=['mota','idf1','precision','recall','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
            results[name]['ms_per_frame']=1000*elapsed[name]/n
            events=a.events;switches=events[events.Type=='SWITCH']
            results[name]['switches']=[dict(frame=int(idx[0]),gt=int(row.OId),id=int(row.HId)) for idx,row in switches.iterrows()]
            events.to_csv(out/f'{name}_mot_events.csv')
        save(out/'recovery_events.json',trackers['recovery'].events)
        save(out/'summary.json',dict(frames=n,baseline_reproduces_saved_tracks=equal,results=results,
            event_counts=dict(Counter(e['type'] for e in trackers['recovery'].events)),dormant=len(trackers['recovery'].dormant)))
        print(json.dumps(results,indent=2),flush=True)
        assert equal,'Baseline replay mismatch'
        save(out/'progress.json',dict(done=n,total=n,completed=True))
    finally:
        cap.release()
        for file in files.values():file.close()

if __name__=='__main__':main()
