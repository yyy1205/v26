"""Offline calibration, frozen hold-out validation, sequential video inference."""
import csv
import json
import time
import cv2
import numpy as np
from .core import grid, covered, sample_frames, compare, aggregate, candidates, digest, save, read


def draw_layout(e,windows,path,frame):
    image=frame.copy();colors={640:(0,180,255),960:(80,200,40),1280:(230,100,40)}
    for w in windows:
        cv2.rectangle(image,(w['x'],w['y']),(w['x']+w['valid_w']-1,w['y']+w['valid_h']-1),colors[w['size']],2)
        cv2.putText(image,w['id'],(w['x']+5,w['y']+23),cv2.FONT_HERSHEY_SIMPLEX,.6,colors[w['size']],2)
    cv2.imwrite(str(path),image)


def draw_problems(e,reports,path):
    image=np.full((e.height,e.width,3),245,np.uint8)
    for r in reports:
        for p in r['problems']:
            x,y=p['xywhr'][:2];color=(30,30,220) if p['kind']=='unmatched_reference' else (0,150,230)
            cv2.circle(image,(round(x),round(y)),5,color,-1)
    cv2.putText(image,'Red: unmatched reference_640 | Orange: localization below threshold',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
    cv2.imwrite(str(path),image)


def samples(e):
    path=e.out/'samples.json'
    if path.exists():return read(path)
    data=sample_frames(e.count,e.cfg['sampling'])
    data.update(frame_indexing='zero-based',fps=e.fps,video_frame_count=e.count)
    save(path,data);return data


class Search:
    def __init__(self,e):
        self.e=e;self.cfg=e.cfg;self.q=e.cfg['quality'];self.s=e.cfg['search']
        self.frames=samples(e)['calibration']
        self.grids={s:grid(e.width,e.height,s,self.cfg['overlap']) for s in [640,960,1280]}
        self.images={i:e.frame(i) for i in self.frames};self.refs={}
        for i in self.frames:
            self.refs[i]=e.detect(i,self.images[i],self.grids[640])
            save(e.out/'reference_640'/f'{i:08d}.json',{'frame':i,'split':'calibration','detections':self.refs[i]})
        self.started=time.perf_counter();self.evaluations=0;self.elapsed_before=0
        self.path=e.out/'search_state.json';self.memo={}
        self.journal_path=e.out/'candidate_trials.json'
        self.trials=read(self.journal_path) if self.journal_path.exists() else {}

    def assess(self,windows):
        key=digest(sorted(w['id'] for w in windows))
        if key in self.memo:return self.memo[key]
        path=self.e.out/'search_trials'/(key+'.json')
        if path.exists():
            data=read(path);result=(data['summary'],data['reports']);self.memo[key]=result;return result
        reports=[]
        for i in self.frames:
            pred=self.e.detect(i,self.images[i],windows)
            r=compare(self.refs[i],pred,self.q);r['frame']=i;reports.append(r)
        result=(aggregate(reports,self.q),reports)
        save(path,{'summary':result[0],'reports':reports})
        self.memo[key]=result;return result

    def checkpoint(self,windows,stage,**kwargs):
        save(self.path,{'windows':windows,'stage':stage,'evaluations':self.evaluations,
             'search_seconds':self.elapsed_before+time.perf_counter()-self.started,**kwargs})

    def log(self,event):
        with (self.e.out/'selection_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
        print(json.dumps(event,ensure_ascii=False),flush=True)

    def exhausted(self):
        return self.evaluations>=self.s['max_evaluations'] or self.elapsed_before+time.perf_counter()-self.started>=self.s['max_seconds']

    def run(self):
        if self.path.exists():
            state=read(self.path);windows=state['windows'];stage=state['stage']
            self.elapsed_before=state['search_seconds'];additions=state.get('additions',0)
        else:windows=self.grids[1280];stage='960';additions=0
        self.evaluations=len(self.trials)
        summary,reports=self.assess(windows)
        for size in [960,640]:
            if stage in ('done','delete') or (stage=='640' and size==960):continue
            if stage!=str(size):additions=0
            stage=str(size)
            while not summary['passes'] and additions<self.s['max_additions_per_size']:
                options=candidates([p for r in reports for p in r['problems']],size,self.e.width,self.e.height,self.s,self.grids[640])
                options=[w for w in options if w['id'] not in {v['id'] for v in windows}];best=None
                for w in options:
                    trial_key=digest(sorted(v['id'] for v in windows+[w]))
                    previous=self.trials.get(trial_key)
                    stage_count=sum(t['size']==size for t in self.trials.values())
                    if previous is None and (self.exhausted() or stage_count>=self.s['max_evaluations_per_size']):continue
                    score,detail=self.assess(windows+[w])
                    gain=score['qualified']-summary['qualified']
                    # Fixed 640 input: measured mean window cost is an estimate only.
                    cost=previous['cost'] if previous else (float(np.median(self.e.batch_costs)) if self.e.batch_costs else 1.)
                    if previous is None:
                        self.trials[trial_key]={'size':size,'cost':cost};save(self.journal_path,self.trials)
                        self.evaluations=len(self.trials)
                    rate=gain/max(cost,1e-9)
                    self.log({'action':'candidate','size':size,'window':w,'net_qualified_gain':gain,'estimated_extra_seconds_per_frame':cost,'summary':score})
                    if gain>=self.s['minimum_net_gain'] and (best is None or rate>best[0]):best=(rate,w,score,detail)
                    self.checkpoint(windows,stage,additions=additions)
                if best is None:break
                _,w,summary,reports=best;windows=windows+[w];additions+=1
                self.log({'action':'accept','window':w,'summary':summary});self.checkpoint(windows,stage,additions=additions)
            if size==960:stage='640';additions=0;self.checkpoint(windows,stage,additions=0)
        if not summary['passes']:
            windows=self.grids[640];summary,reports=self.assess(windows);fallback=True
            self.log({'action':'fallback_reference_640','reason':'calibration constraints not reached'})
        elif stage=='done' and state.get('fallback',False):fallback=True
        else:
            fallback=False;changed=True
            # Single-deletion passes converge; independent of addition search budget.
            while changed:
                changed=False
                for w in list(windows):
                    trial=[v for v in windows if v['id']!=w['id']]
                    if not covered(trial,self.e.width,self.e.height):continue
                    score,detail=self.assess(trial)
                    self.log({'action':'try_delete','window':w,'summary':score})
                    if score['passes']:
                        windows=trial;summary,reports=score,detail;changed=True
                        self.checkpoint(windows,'delete');self.log({'action':'delete','window':w,'summary':summary});break
        assert covered(windows,self.e.width,self.e.height)
        self.checkpoint(windows,'done',fallback=fallback)
        layout={'run_token':self.e.run_token,'frozen':True,'calibration_frames':self.frames,'windows':windows,
                'video_size':[self.e.width,self.e.height],'quality':self.q,'calibration_summary':summary,
                'fallback_reference_640':fallback,'method':'greedy additions and single deletions; no global optimality claim'}
        save(self.e.out/'layout.json',layout);save(self.e.out/'calibration_metrics.json',{'summary':summary,'per_frame':reports})
        draw_layout(self.e,windows,self.e.out/'layout.png',self.images[self.frames[0]])
        draw_problems(self.e,reports,self.e.out/'calibration_problems.png');return layout


def validate(e):
    layout=read(e.out/'layout.json')
    if layout['run_token']!=e.run_token:raise ValueError('Layout experiment mismatch')
    frames=samples(e)['validation'];q=e.cfg['quality']
    grids={s:grid(e.width,e.height,s,e.cfg['overlap']) for s in [640,960,1280]}
    schemes={'fixed_640':grids[640],'fixed_960':grids[960],'fixed_1280':grids[1280],
             'joint_960_1280':grids[960]+grids[1280],'mixed':layout['windows']}
    e.warmup();reports={k:[] for k in schemes};timings={k:[] for k in schemes};rows=[]
    for order,index in enumerate(frames):
        frame=e.frame(index);reference=e.detect(index,frame,grids[640],cached=True)
        save(e.out/'reference_640'/f'{index:08d}.json',{'frame':index,'split':'validation','detections':reference})
        names=list(schemes);names=names[order%5:]+names[:order%5]
        for name in names:
            checkpoint=e.out/'validation_trials'/f'{index:08d}_{name}.json'
            if checkpoint.exists():entry=read(checkpoint)
            else:
                times=[];full_times=[]
                for _ in range(e.cfg['benchmark']['repeats']):
                    pred,seconds=e.timed(index,frame,schemes[name]);full_times.append(seconds)
                    times.append(e.last_detection_mapping_seconds)
                r=compare(reference,pred,q);r['frame']=index
                entry={'report':r,'seconds':times,'full_pipeline_seconds':full_times,
                       'timing_scope':'model call (includes internal preprocessing/postprocessing) plus CPU transfer and OBB coordinate mapping; excludes crop, ROI, fusion, I/O',
                       'detections':pred};save(checkpoint,entry)
            reports[name].append(entry['report']);timings[name].extend(entry['seconds'])
            rows.append({'scheme':name,'frame':index,'windows':len(schemes[name]),'mean_seconds':float(np.mean(entry['seconds'])),**aggregate([entry['report']],q)})
        print(f'Validation frame {order+1}/{len(frames)} complete (real inference)',flush=True)
    summary={name:{**aggregate(reports[name],q),'windows':len(schemes[name]),'mean_seconds':float(np.mean(timings[name])),
                   'p95_seconds':float(np.percentile(timings[name],95))} for name in schemes}
    quality=summary['mixed']['passes'];speed=summary['fixed_640']['mean_seconds']/summary['mixed']['mean_seconds']
    # Hold-out validation cannot modify the searched layout; emit a separate fallback.
    deployment=layout if quality else {**layout,'windows':grids[640],'fallback_reference_640':True,'validation_fallback':True}
    save(e.out/'deployment_layout.json',deployment)
    save(e.out/'validation.json',{'relative_to':'reference_640, not human ground truth',
         'timing_scope':'detection_and_coordinate_mapping_only; full pipeline times saved separately in validation_trials', 'schemes':summary,
         'mixed_quality_passes':quality,'measured_speedup_vs_640':speed,
         'optimization_success':quality and speed>1 and len(layout['windows'])<len(grids[640]),
         'validation_reused_for_search':False,'per_frame':rows})
    with (e.out/'validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    draw_problems(e,reports['mixed'],e.out/'validation_problems.png');return summary


def video(e,layout_path,max_frames=None):
    layout=read(layout_path)
    if layout['run_token']!=e.run_token or not layout['frozen']:raise ValueError('Frozen layout mismatch')
    if not covered(layout['windows'],e.width,e.height):raise ValueError('Incomplete frame coverage')
    e.warmup();directory=e.out/('video_smoke' if max_frames else 'video_detections');directory.mkdir(exist_ok=True)
    identity=digest(layout);statepath=directory/'state.json'
    state=read(statepath) if statepath.exists() else {'layout_digest':identity,'completed_frames':0,'wall_seconds':0.,'detection_seconds':0.}
    if state['layout_digest']!=identity:raise ValueError('Video outputs use a different layout')
    target=min(e.count,max_frames) if max_frames else e.count
    start=state['completed_frames'];session_start=time.perf_counter();previous_wall=state['wall_seconds']
    e.cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    for index in range(start,target):
        begin=time.perf_counter();ok,frame=e.cap.read()
        if not ok:raise RuntimeError(f'Video decode failed at {index}, no skipping allowed')
        pred,seconds=e.timed(index,frame,layout['windows'])
        save(directory/f'{index:08d}.json',{'frame':index,'timestamp_s':index/e.fps,'detections':pred,'detection_seconds':seconds})
        state['completed_frames']=index+1;state['detection_seconds']+=seconds
        state['wall_seconds']=previous_wall+time.perf_counter()-session_start;save(statepath,state)
        if max_frames:
            preview=frame.copy()
            for d in pred:cv2.polylines(preview,[np.asarray(d['points'],np.int32)],True,(0,255,0),2)
            cv2.imwrite(str(directory/f'{index:08d}.png'),preview)
        if (index+1)%100==0:print(f'Video {index+1}/{target}',flush=True)
    state['complete_video']=target==e.count and state['completed_frames']==e.count
    offline=read(e.out/'offline_cost.json')['total_seconds'] if (e.out/'offline_cost.json').exists() else 0.
    with (directory/'detections.jsonl').open('w',encoding='utf-8') as f:
        for index in range(target):f.write(json.dumps(read(directory/f'{index:08d}.json'),ensure_ascii=False)+'\n')
    state['wall_seconds']=previous_wall+time.perf_counter()-session_start
    state['offline_plus_video_seconds']=offline+state['wall_seconds']
    state['wall_protocol']='Includes seek, decode, detection, frame JSON, intermediate checkpoints and JSONL consolidation; excludes initialization/warmup and final state write. Smoke also includes preview I/O.'
    save(statepath,state)
    return state
