"""Replay frozen C detections for approved E/F startup=10 comparison."""
import ast,json,time,hashlib,types
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from run_fragment_ablation_30s import ROOT,load_gt,ious,save
import cv2,numpy as np,torch,motmetrics as mm
from mixed_slice.roi import ROI
from ultralytics.trackers.identity_recovery import RecoveryPolicy,RecoveryBOTSORT,VRAIEncoder

def main():
    source=ROOT/'outputs/segment3_60_90_ablation'
    out=ROOT/'outputs/segment3_60_90_entry_memory'
    out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise RuntimeError('Completed run exists; preserve its results')
    p=json.loads((ROOT/'outputs/segment3_60_90_image_edge/protocol.json').read_text())
    previous=json.loads((ROOT/'outputs/segment3_60_90_image_edge/summary.json').read_text())
    old=json.loads((source/'corrected_gt_v4/summary.json').read_text())
    p['gt']=str(source/'corrected_gt_v4/mota_corrected_v4.xml')
    p['gt_sha256']=old['gt_correction']['corrected_sha256']
    start,stop=p['start_frame'],p['stop_frame_exclusive'];n=stop-start
    torch.set_num_threads(4);cv2.setNumThreads(4)
    roi=ROI(p['detector']['roi'],5120,2700)
    assert hashlib.sha256(Path(p['gt']).read_bytes()).hexdigest()==p['gt_sha256']
    assert hashlib.sha256(Path(p['reid']).read_bytes()).hexdigest()==p['reid_sha256']
    gt=load_gt(stop,roi,p['gt'])
    tree=ast.parse((ROOT/'tracktworoi.py').read_text(encoding='utf-8-sig'))
    ns={'np':np,'cv2':cv2}
    exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='OBBResultsAdapter'],type_ignores=[]),'adapter','exec'),ns)
    encoder=VRAIEncoder(Path(p['reid']));settings=types.SimpleNamespace(**p['tracker'])
    trackers={}
    for name,prev in p['policies'].items():
        policy=RecoveryPolicy(**dict(prev,startup_frames=10))
        assert all(asdict(policy)[k]==v for k,v in prev.items())
        trackers[name]=RecoveryBOTSORT(settings,roi.mask,encoder,policy)
    protocol=dict(p,policies={k:asdict(t.policy) for k,t in trackers.items()},
        experiment='E/F entry memory enabled; all previous image-edge policy fields unchanged; GT v4',
        source=str(source),detections_sha256=hashlib.sha256((source/'C_ios_area.jsonl').read_bytes()).hexdigest(),
        current_source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['retest_segment3_entry_memory.py','ultralytics/trackers/identity_recovery.py']})
    save(out/'protocol.json',protocol)
    acc={k:mm.MOTAccumulator(auto_id=False) for k in trackers};elapsed=Counter()
    files={k:(out/f'{k}.jsonl').open('w') for k in trackers}
    cap=cv2.VideoCapture(p['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,start);begun=time.perf_counter()
    try:
        for i,line in enumerate((source/'C_ios_area.jsonl').open()):
            r=json.loads(line);f=r['frame'];assert f==start+i
            ok,img=cap.read();assert ok
            g=gt[f];names=list(trackers)
            if i%2:names.reverse()
            for name in names:
                ts=time.perf_counter();tracks=trackers[name].update(ns['OBBResultsAdapter'](r['detections']),img=img)
                elapsed[name]+=time.perf_counter()-ts
                tracks=[t for t in tracks if roi.contains({'xywhr':t[:5]})]
                sim=ious([x['xywhr'] for x in g],[t[:5] for t in tracks]);dist=1-sim;dist[sim<.5]=np.nan
                acc[name].update([x['id'] for x in g],[int(t[5]) for t in tracks],dist,frameid=f)
                files[name].write(json.dumps(dict(frame=f,tracks=[t.tolist() for t in tracks]))+'\n')
            if i%50==0:
                progress=dict(done=i+1,total=n,seconds=time.perf_counter()-begun,
                    events={k:dict(Counter(e['type'] for e in t.events)) for k,t in trackers.items()})
                save(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        assert i+1==n
        mh=mm.metrics.create();results={};audits={}
        for name,t in trackers.items():
            a=acc[name];ev=a.events;ev.to_csv(out/f'{name}_mot_events.csv')
            m=mh.compute(a,metrics=['mota','idf1','precision','recall','num_switches','num_fragmentations','num_false_positives','num_misses'],name=name).iloc[0].to_dict()
            events=[dict(e,frame=e['frame']+start) for e in t.events]
            save(out/f'{name}_recovery_events.json',events)
            m.update(num_transfers=int((ev.Type=='TRANSFER').sum()),track_ms=elapsed[name]*1000/n,
                     event_counts=dict(Counter(e['type'] for e in events)),dormant=len(t.dormant))
            m['target_gt']={}
            for gid in (505,524,527,448,275,285,250,234,272):
                sub=ev[(ev.OId==gid)&ev.Type.isin(['MATCH','SWITCH','MISS'])]
                m['target_gt'][gid]=dict(matches=int(sub.Type.isin(['MATCH','SWITCH']).sum()),misses=int((sub.Type=='MISS').sum()),switches=int((sub.Type=='SWITCH').sum()))
            audit=[];matches=ev[ev.Type.isin(['MATCH','SWITCH'])].reset_index()
            for e in events:
                if e['type']!='recovered':continue
                hist=matches[matches.HId==e['id']];prior=hist[hist.FrameId<e['frame']];future=hist[hist.FrameId>=e['frame']]
                before=None if prior.empty else int(prior.iloc[-1].OId)
                after=None if future.empty else int(future.iloc[0].OId)
                audit.append(dict(e,previous_gt=before,next_gt=after,gt_consistent=None if before is None or after is None else before==after))
            m['identity_events']=[dict(frame=int(idx[0]),type=str(row.Type),gt=int(row.OId),id=int(row.HId)) for idx,row in ev[ev.Type.isin(['SWITCH','TRANSFER'])].iterrows()]
            results[name]=m;audits[name]=audit
        save(out/'summary.json',dict(frames=n,results=results,recovery_audit=audits))
        lines=['# Segment3 entry-memory retest','',
            '60-90s; lightweight detector, slice1600, overlap20%, input640, 8D, startup10. Frozen C detections; corrected GT v4 for old and new metrics. Only entry-memory logic added to previous image-edge policy.','',
            '|Configuration|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
        rows=[('C baseline',old['results']['C_ios_area'])]
        for name,m in results.items():rows.extend([(name+' OLD',previous['results'][name]),(name+' NEW',m)])
        for name,m in rows:
            lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
        lines+=['','## Recovery audit','']
        for name,audit in audits.items():
            lines.append(f"- {name}: {results[name]['event_counts']}; target GT: {results[name]['target_gt']}")
            for e in audit:lines.append(f"  - frame {e['frame']}: GT{e['previous_gt']} -> GT{e['next_gt']}, consistent={e['gt_consistent']}, dormant={e['from_dormant']}, similarity={e['similarity']:.4f}")
        lines+=['','Diagnostic retest on a previously inspected segment, not independent validation. GT used only for evaluation. Original artifacts preserved.']
        (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        save(out/'progress.json',dict(done=n,total=n,completed=True))
        print(json.dumps(results,indent=2),flush=True)
    finally:
        cap.release()
        for file in files.values():file.close()

if __name__=='__main__':main()
