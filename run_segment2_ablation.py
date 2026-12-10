"""Approved frozen six-arm experiment on 0037 [30,60) seconds."""
import argparse, json, math, time, types, hashlib
from collections import Counter
from dataclasses import asdict
import run_fragment_ablation_30s as common
from run_fragment_ablation_30s import ROOT, save, load_gt, ious
import cv2, numpy as np, torch, motmetrics as mm
import prune_mobilenetv4_obb
import fragment_ablation as ab
from mixed_slice.engine import Engine
from mixed_slice.core import grid
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.identity_recovery import RecoveryBOTSORT, RecoveryPolicy, VRAIEncoder

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int)
    ap.add_argument('--start-seconds',type=float,default=30)
    ap.add_argument('--end-seconds',type=float,default=60)
    ap.add_argument('--startup-frames',type=int,default=5)
    ap.add_argument('--out',type=__import__('pathlib').Path)
    ap.add_argument('--gt',type=__import__('pathlib').Path)
    ap.add_argument('--exclude-truncation',action='store_true')
    ap.add_argument('--recovery-min-iou',type=float,default=.10)
    ap.add_argument('--slice-size',type=int,default=1600)
    ap.add_argument('--overlap-ratio',type=float,default=.2)
    ap.add_argument('--config',type=__import__('pathlib').Path,default=ROOT/'scene_slices_config.json')
    args=ap.parse_args()
    assert 0<=args.start_seconds<args.end_seconds and args.startup_frames>=0
    assert 0<=args.recovery_min_iou<=1
    assert args.slice_size>0 and 0<=args.overlap_ratio<1
    out=args.out or ROOT/'outputs'/('segment2_30_60_ablation_smoke' if args.limit else 'segment2_30_60_ablation')
    if (out/'summary.json').exists():raise RuntimeError('Completed results exist; use a new output directory')
    out.mkdir(exist_ok=True);(out/'cache').mkdir(exist_ok=True)
    common.OUT=out;adapter=common.source_components().OBBResultsAdapter
    torch.set_num_threads(4);cv2.setNumThreads(4)
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    cfg['model']=str(ROOT/'runs/obb/prune_slimneck_200_20/finetune/weights/best.pt')
    engine=Engine(cfg,out/'engine');roi=engine.roi
    roi_path=__import__('pathlib').Path(cfg['roi']['path'])
    save(out/'roi_snapshot.json',json.loads(roi_path.read_text(encoding='utf-8')))
    assert cfg['inference']['input_size']==640 and cfg['inference']['batch_size']==8
    assert cfg['roi']['mode']=='filter_only'
    windows=[w for w in grid(engine.width,engine.height,args.slice_size,args.overlap_ratio) if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    start=math.ceil(args.start_seconds*engine.fps);stop=min(math.ceil(args.end_seconds*engine.fps),engine.count)
    if args.limit:stop=min(stop,start+args.limit)
    n=stop-start
    gt_path=args.gt or ROOT/'outputs/identity_recovery_slim1600r20_8d/corrected_gt_v2/mota_corrected_v2.xml'
    gt=load_gt(stop,roi,gt_path)
    assert all(len(gt[f])>0 for f in range(start,stop)), 'Missing GT coverage'
    old=json.loads((ROOT/'outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned/protocol.json').read_text())
    settings=types.SimpleNamespace(**old['tracker_args'])
    weight=ROOT.parent/'deep-person-reid-master/scripts/log/osnet_ain_x1_0_vrai_softmax_cosinelr/model/model.pth.tar-100'
    encoder=VRAIEncoder(weight)
    exit_info=json.loads(__import__('pathlib').Path(cfg['exit_annotations']).read_text(encoding='utf-8')) if cfg.get('exit_annotations') else None
    regions=tuple(exit_info['exits']) if exit_info else ()
    entry_regions=tuple(exit_info.get('entries',())) if exit_info else ()
    if exit_info:
        assert exit_info['image_size']==[engine.width,engine.height] and exit_info['video']==cfg['video']
        save(out/'exit_annotations_snapshot.json',exit_info)
    variants=dict(A_nms='A_nms',B_ios_conf='B_ios_conf',C_ios_area='C_ios_area',D_truncation='D_truncation',E_short_recovery='C_ios_area',F_full_recovery='C_ios_area')
    if args.exclude_truncation:variants.pop('D_truncation')
    trackers={k:BOTSORT(settings) for k in variants if k not in ('E_short_recovery','F_full_recovery')}
    trackers['E_short_recovery']=RecoveryBOTSORT(settings,roi.mask,encoder,RecoveryPolicy(retain_dormant=False,startup_frames=args.startup_frames,custom_exit_regions=regions,custom_entry_regions=entry_regions,min_recovery_iou=args.recovery_min_iou))
    trackers['F_full_recovery']=RecoveryBOTSORT(settings,roi.mask,encoder,RecoveryPolicy(startup_frames=args.startup_frames,custom_exit_regions=regions,custom_entry_regions=entry_regions,min_recovery_iou=args.recovery_min_iou))
    protocol=dict(start_frame=start,stop_frame_exclusive=stop,frames=n,fps=engine.fps,video_size=[engine.width,engine.height],time_range=f'[{args.start_seconds:g},{args.end_seconds:g})',
        gt=str(gt_path),gt_sha256=hashlib.sha256(gt_path.read_bytes()).hexdigest(),video=cfg['video'],
        roi_sha256=hashlib.sha256(roi_path.read_bytes()).hexdigest(),roi_snapshot='roi_snapshot.json',
        detector=cfg,windows=windows,slice_size=args.slice_size,overlap=args.overlap_ratio,tracker=vars(settings),variants=variants,
        policies={k:asdict(t.policy) for k,t in trackers.items() if isinstance(t,RecoveryBOTSORT)},
        reid=str(weight),reid_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
        independent_initialization=True,gt_observations=sum(len(gt[f]) for f in range(start,stop)),
        frame_note='jsonl frame and MOT FrameId are absolute video indices; tracker events converted to absolute indices.',
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['run_segment2_ablation.py','ultralytics/trackers/identity_recovery.py','fragment_ablation.py']})
    if exit_info:protocol['exit_annotations_sha256']=hashlib.sha256(__import__('pathlib').Path(cfg['exit_annotations']).read_bytes()).hexdigest()
    save(out/'protocol.json',protocol)
    cap=cv2.VideoCapture(cfg['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    acc={k:mm.MOTAccumulator(auto_id=False) for k in variants}
    timing={k:Counter() for k in variants};detstats={k:Counter() for k in variants}
    files={k:(out/f'{k}.jsonl').open('w') for k in variants}
    begun=time.perf_counter();raw_times=[]
    try:
        for f in range(start,stop):
            ok,img=cap.read();assert ok
            ts=time.perf_counter();cache=out/'cache'/f'{f:06d}.json'
            cached=cache.exists()
            if cached:raw=json.loads(cache.read_text())
            else:
                raw=engine.raw(f,img,windows,cached=False)
                raw=[d for d in raw if min(d['xywhr'][2:4])>=20 and roi.contains(d)]
                save(cache,raw)
            raw_times.append(dict(frame=f,cached=cached,seconds=time.perf_counter()-ts))
            processed={};cost={};audits={}
            for v in set(variants.values()):
                ts=time.perf_counter();ds,audit=ab.apply(raw,v,engine.width,engine.height)
                processed[v]=[d for d in ds if roi.contains(d)]
                cost[v]=time.perf_counter()-ts;audits[v]=audit
            g=gt[f];gboxes=[x['xywhr'] for x in g]
            names=list(variants);shift=(f-start)%len(names);names=names[shift:]+names[:shift]
            for name in names:
                v=variants[name];dets=processed[v];timing[name]['post_seconds']+=cost[v]
                ts=time.perf_counter();tracks=trackers[name].update(adapter(dets),img=img)
                timing[name]['track_seconds']+=time.perf_counter()-ts
                tracks=[t for t in tracks if roi.contains({'xywhr':t[:5]})]
                sim=ious(gboxes,[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
                acc[name].update([x['id'] for x in g],[int(t[5]) for t in tracks],dist,frameid=f)
                mat=ious(gboxes,[d['xywhr'] for d in dets])
                if mat.size:mat*=np.array([x['cls'] for x in g])[:,None]==np.array([x['cls'] for x in dets])[None,:]
                gi,pi=common.matching(mat)
                detstats[name].update(dict(gt=len(g),tp=len(gi),fp=len(dets)-len(pi),fn=len(g)-len(gi)))
                files[name].write(json.dumps(dict(frame=f,detections=dets,tracks=[t.tolist() for t in tracks],audit=audits[v]),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x))+'\n')
            if (f-start)%20==0:
                progress=dict(done=f-start+1,total=n,absolute_frame=f,seconds=time.perf_counter()-begun,
                    events={k:dict(Counter(e['type'] for e in t.events)) for k,t in trackers.items() if isinstance(t,RecoveryBOTSORT)})
                save(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        results={};mh=mm.metrics.create()
        for name,a in acc.items():
            m=mh.compute(a,metrics=['mota','idf1','precision','recall','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
            m.update(num_transfers=int((a.events.Type=='TRANSFER').sum()),track_ms=timing[name]['track_seconds']*1000/n,post_ms=timing[name]['post_seconds']*1000/n,detection=dict(detstats[name]))
            a.events.to_csv(out/f'{name}_mot_events.csv')
            t=trackers[name]
            if isinstance(t,RecoveryBOTSORT):
                events=[dict(e,frame=e['frame']+start) for e in t.events]
                save(out/f'{name}_recovery_events.json',events)
                m.update(event_counts=dict(Counter(e['type'] for e in events)),dormant=len(t.dormant))
            results[name]=m
        save(out/'summary.json',dict(frames=n,results=results,raw_timing=raw_times))
        save(out/'progress.json',dict(done=n,total=n,completed=True))
        print('COMPLETED',flush=True)
    finally:
        cap.release();engine.cap.release()
        for file in files.values():file.close()

if __name__=='__main__':main()
