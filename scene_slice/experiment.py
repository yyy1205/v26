"""Uniform-policy calibration, frozen validation and sequential deployment."""
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
from mixed_slice.engine import Engine,sync
from mixed_slice.core import read,save,digest
from .policy import plans,samples,frame_report,metrics,region_reports,choose,pareto,covered_scope,infer_overlaps


class SceneEngine(Engine):
    def predict(self,images):
        if not getattr(self,'profiling',False):return super().predict(images)
        sync();start=time.perf_counter();result=super().predict(images);sync()
        self.parts['model_call']+=time.perf_counter()-start
        for r in result:
            for key in ['preprocess','inference','postprocess']:
                self.parts[key]+=float(r.speed[key])/1000.
        return result

    def fuse(self,raw):
        start=time.perf_counter();result=super().fuse(raw)
        if getattr(self,'profiling',False):self.parts['fusion']+=time.perf_counter()-start
        return result

    def measure(self,index,frame,windows):
        self.parts={k:0. for k in ['model_call','preprocess','inference','postprocess','fusion']}
        self.profiling=True
        try:pred,total=self.timed(index,frame,windows)
        finally:self.profiling=False
        p=self.parts;mapping=max(0.,self.last_detection_mapping_seconds-p['model_call'])
        timing={'crop_preprocess_seconds':self.last_crop_seconds+self.last_roi_seconds+p['preprocess'],
                'model_inference_seconds':p['inference'],
                'mapping_fusion_seconds':mapping+p['postprocess']+p['fusion']}
        timing['framework_other_seconds']=max(0.,total-sum(timing.values()))
        timing['full_detection_seconds']=total
        timing['model_call_seconds']=p['model_call'];timing['coordinate_mapping_seconds']=mapping
        timing['fusion_seconds']=p['fusion']
        return pred,timing


def csv_save(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def setup(e):
    path=e.out/'samples.json'
    if not path.exists():save(path,samples(e.count,e.fps,e.cfg['sampling']))
    sample=read(path)
    if e.cfg['candidates'].get('overlap_mode')=='reference_geometry':
        derived_path=e.out/'overlap_derivation.json'
        if derived_path.exists():
            derived=read(derived_path)
            if derived['run_token']!=e.run_token:raise ValueError('Overlap derivation identity mismatch')
        else:
            reference_plan=plans(e,[])[0][0]
            detections=[]
            for index in sample['calibration']:
                detections.extend(reference(e,index,e.frame(index),reference_plan,'calibration'))
            derived=infer_overlaps(detections,e.cfg['candidates']['geometry'])
            derived.update(run_token=e.run_token,source_frames=sample['calibration'],validation_used=False)
            save(derived_path,derived)
        candidates,dual=plans(e,derived['overlap_pixels'])
    else:candidates,dual=plans(e)
    save(e.out/'plans.json',{'uniform_plans':candidates,'dual_scale':dual,
                           'target_scale_constraint':{'minimum':e.cfg['constraints'].get('min_target_linear_scale',0),
                               'excluded_sizes':[v for v in e.cfg['candidates']['sizes'] if e.cfg['reference']['size']/v<e.cfg['constraints'].get('min_target_linear_scale',0)],
                               'scope':'Uniform candidate selection and deployment. Dual-scale is a historical comparison only, never eligible for selection.'},
                           'roi_skip_rule':'skip only windows with zero valid ROI pixels; retain all original pixels'})
    return sample,candidates,dual


def reference(e,index,frame,plan,split):
    path=e.out/'reference'/f'{index:08d}.json'
    if path.exists():return read(path)['detections']
    detections=e.detect(index,frame,plan['windows'],cached=True)
    save(path,{'frame':index,'timestamp_s':index/e.fps,'split':split,'plan':plan['id'],
               'meaning':'reference detections, not manual ground truth','detections':detections})
    return detections


def evaluate(e,split,selected_plans,sample,refplan):
    e.warmup();reports={p['id']:[] for p in selected_plans};times={p['id']:[] for p in selected_plans}
    regions={p['id']:[] for p in selected_plans};rows=[]
    block_by_frame={r['frame']:r['block'] for r in sample['records']}
    for order,index in enumerate(sample[split]):
        frame=e.frame(index);ref=reference(e,index,frame,refplan,split)
        rotation=order%len(selected_plans);ordered=selected_plans[rotation:]+selected_plans[:rotation]
        for plan in ordered:
            name=plan['id'];path=e.out/split/'trials'/f'{index:08d}_{name}.json'
            if path.exists():entry=read(path)
            else:
                pred=e.detect(index,frame,plan['windows'],cached=True)
                report=frame_report(ref,pred,e.cfg['constraints']);measurements=[]
                for repeat in range(e.cfg['benchmark']['repeats']):
                    real_pred,measurement=e.measure(index,frame,plan['windows']);measurements.append(measurement)
                # Metrics describe the final real-inference output, not a cached approximation.
                report=frame_report(ref,real_pred,e.cfg['constraints']);report.update(frame=index,block=block_by_frame[index])
                cols,rs=e.cfg['spatial_grid']
                local=region_reports(ref,real_pred,report,cols,rs,e.width,e.height) if cols and rs else []
                entry={'report':report,'measurements':measurements,'detections':real_pred,'regions':local,
                       'plan_digest':digest(plan['windows']),'run_token':e.run_token}
                save(path,entry)
            if entry['run_token']!=e.run_token or entry['plan_digest']!=digest(plan['windows']):raise ValueError('Trial identity mismatch')
            reports[name].append(entry['report']);times[name]+=entry['measurements']
            regions[name].extend(entry['regions'])
            m=metrics([entry['report']],e.cfg['constraints'],local=True)
            rows.append({'plan':name,'frame':index,'timestamp_s':index/e.fps,'block':block_by_frame[index],
                         'windows':len(plan['windows']),**m,
                         **{k:float(np.mean([t[k] for t in entry['measurements']])) for k in entry['measurements'][0]}})
        print(f'{split}: {order+1}/{len(sample[split])} frames complete',flush=True)
    summary=[];blocks=[];spatial=[]
    for plan in selected_plans:
        name=plan['id'];m=metrics(reports[name],e.cfg['constraints'])
        summary.append({'id':name,'windows':len(plan['windows']),'metrics':m,
                        'mean_seconds':float(np.mean([t['full_detection_seconds'] for t in times[name]])),
                        'p95_seconds':float(np.percentile([t['full_detection_seconds'] for t in times[name]],95)),
                        'stages':{k:float(np.mean([t[k] for t in times[name]])) for k in times[name][0]}})
        for block in sorted({r['block'] for r in reports[name]}):
            blocks.append({'plan':name,'block':block,**metrics([r for r in reports[name] if r['block']==block],e.cfg['constraints'],True)})
        for region in sorted({r['region'] for r in regions[name]}):
            spatial.append({'plan':name,'region':region,**metrics([r for r in regions[name] if r['region']==region],e.cfg['constraints'],True)})
    directory=e.out/split;directory.mkdir(exist_ok=True)
    save(directory/'summary.json',{'relative_to':'small-slice reference detections, not manual ground truth','plans':summary,
                                  'per_frame':rows,'time_blocks':blocks,'spatial_regions':spatial,
                                  'constraints':e.cfg['constraints'],'empty_reference':'not_applicable',
                                  'local_statistics':'diagnostic only; insufficient samples are not passing evidence',
                                  'timing':'decoded frames; crop, preprocessing, true inference, coordinate mapping and fusion; no disk I/O or decode'})
    csv_save(directory/'per_frame.csv',rows)
    csv_save(directory/'summary.csv',[{'plan':s['id'],'windows':s['windows'],**s['metrics'],**s['stages']} for s in summary])
    csv_save(directory/'time_blocks.csv',blocks);csv_save(directory/'spatial_regions.csv',spatial)
    return summary


def draw_layout(e,plan,name):
    frame=e.frame(0)
    if e.roi is not None:frame=e.roi.preview(frame)
    for w in plan['windows']:
        cv2.rectangle(frame,(w['x'],w['y']),(w['x']+w['valid_w']-1,w['y']+w['valid_h']-1),(255,170,30),3)
    cv2.imwrite(str(e.out/name),frame)


def draw_pareto(e,summary,frontier,chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    rates=[]
    for rank,s in enumerate(summary):
        r=s['metrics']['reference_recovery']
        if r is None:continue
        rates.append(r*100)
        color='tab:green' if s['metrics']['passes'] else 'tab:red'
        ax.scatter(s['mean_seconds']*1000,r*100,c=color,marker='*' if s['id']==chosen else 'o',s=130 if s['id']==chosen else 35)
        ax.annotate(s['id'],(s['mean_seconds']*1000,r*100),fontsize=7,xytext=(3,6+14*(rank%3)),textcoords='offset points')
    line=sorted([s for s in summary if s['id'] in frontier],key=lambda s:s['mean_seconds'])
    ax.plot([s['mean_seconds']*1000 for s in line],[s['metrics']['reference_recovery']*100 for s in line],':',color='gray')
    ax.axhline(e.cfg['constraints']['min_reference_recovery']*100,color='gray',linestyle='--')
    ax.set(xlabel='Full detection time / decoded frame (ms)',ylabel='Reference recovery (%)',title='Calibration only: green=quality pass, red=fail, star=selected')
    if rates:ax.set_ylim(max(0,min(min(rates),e.cfg['constraints']['min_reference_recovery']*100)-.5),100.8)
    ax.margins(x=.12)
    fig.tight_layout();fig.savefig(e.out/'speed_recovery.png',dpi=160);plt.close(fig)


def calibrate(e):
    sample,candidates,dual=setup(e);ref=candidates[0]
    if (e.out/'selected.json').exists():return read(e.out/'selected.json')
    summary=evaluate(e,'calibration',candidates+[dual],sample,ref)
    selected,reason=choose(summary);plan=next(p for p in candidates if p['id']==selected)
    frontier=pareto(summary)
    result={'run_token':e.run_token,'frozen':True,'video_size':[e.width,e.height],'selected_plan':plan,'reference_plan':ref,
            'reason':reason,'fallback_reference':selected=='reference','pareto_ids':frontier,
            'selection_scope':'fastest measured passing uniform candidate in configured finite grid; not global optimality',
            'validation_used_for_selection':False,'constraints':e.cfg['constraints']}
    save(e.out/'selected.json',result);save(e.out/'pareto.json',[s for s in summary if s['id'] in frontier])
    draw_layout(e,plan,'selected_layout.jpg');draw_layout(e,ref,'reference_layout.jpg')
    draw_pareto(e,summary,frontier,selected);return result


def validate(e):
    path=e.out/'selected.json'
    if not path.exists():raise ValueError('Run calibrate first')
    selected=read(path)
    if selected['run_token']!=e.run_token:raise ValueError('Frozen policy mismatch')
    sample,_,dual=setup(e);ref=selected['reference_plan'];plan=selected['selected_plan']
    compare_plans=[ref,dual]+([plan] if plan['id']!='reference' else [])
    summary=evaluate(e,'validation',compare_plans,sample,ref)
    choice=next(s for s in summary if s['id']==plan['id']);baseline=next(s for s in summary if s['id']=='reference')
    passed=choice['metrics']['passes'];delta=baseline['mean_seconds']-choice['mean_seconds']
    result={'run_token':e.run_token,'frozen':True,'video_size':[e.width,e.height],
            'evidence_scope':e.cfg.get('execution_scope','full'),
            'plan':plan if passed else ref,'independent_validation_passed':passed,
            'validation_status':'passed' if passed else 'failed_independent_validation',
            'fallback_reference':not passed or selected['fallback_reference'],
            'optimization_success':passed and not selected['fallback_reference'] and delta>0,
            'seconds_saved_per_frame':delta if passed and delta>0 else None,
            'validation_used_for_reselection':False,
            'warning':'A failed holdout must not be reused to tune another policy; recalibration requires a fresh holdout.'}
    save(e.out/'deployment.json',result);draw_layout(e,result['plan'],'deployment_layout.jpg');return result


def report(e):
    selected=read(e.out/'selected.json') if (e.out/'selected.json').exists() else None
    if not selected:return
    cost=read(e.out/'cost.json') if (e.out/'cost.json').exists() else {'calibration_seconds':0.,'validation_seconds':0.}
    lines=['# 场景自适应统一切片报告','',
           '指标为参考恢复率与定位一致性，不是人工真值精度。ROI只过滤窗口/框，送入模型的切片保留原始像素。',
           '沿用原跟踪代码短边20像素过滤、截断/拼接、NMM、旋转NMS和跨类别NMM，无新增碎片策略。',
           '',f"校准选择：{selected['selected_plan']['id']}；原因：{selected['reason']}。",'']
    if e.cfg.get('execution_scope')=='smoke':
        lines.insert(2,'**本次仅为2校准帧＋2验证帧的冒烟测试；速度与恢复率只说明这些样本，不作为完整场景选型结论。**')
    for phase in ['calibration','validation']:
        path=e.out/phase/'summary.json'
        if not path.exists():continue
        lines += [f'## {phase}','', '| 配置 | 窗口 | 参考恢复率 | 匹配IoU中位数/P10 | 完整检测ms/帧 | 达标 |','|---|---:|---:|---:|---:|---|']
        for s in read(path)['plans']:
            m=s['metrics'];fmt=lambda x:'不适用' if x is None else f'{x:.4f}'
            lines.append(f"| {s['id']} | {s['windows']} | {fmt(m['reference_recovery'])} | {fmt(m['matched_iou_median'])}/{fmt(m['matched_iou_p10'])} | {s['mean_seconds']*1000:.2f} | {m['passes']} |")
        lines+=['']
    deploy_path=e.out/'deployment.json'
    if deploy_path.exists():
        deployment=read(deploy_path);delta=deployment['seconds_saved_per_frame']
        breakeven=int(np.ceil(cost['calibration_seconds']/delta)) if deployment['optimization_success'] and delta else None
        deployment['calibration_break_even_frames']=breakeven
        deployment['calibration_cost_seconds']=cost['calibration_seconds'];save(deploy_path,deployment)
        lines += [f"独立验证：{deployment['validation_status']}；优化成功：{deployment['optimization_success']}。",
                  f"一次性标定耗时：{cost['calibration_seconds']:.2f}秒；验证耗时：{cost['validation_seconds']:.2f}秒。",
                  f"按独立验证每帧节省计算的标定回本帧数：{breakeven if breakeven is not None else '不计算：未证实有效加速'}。",'']
    lines+=['主测速包含裁剪、预处理、推理、坐标还原和融合，不包含解码/I/O；视频端到端入口单独记录。',
            '无参考目标记为不适用；局部样本不足明确标记，不作为充分达标证据。局部统计为诊断，选择使用配置中的总体门槛。',
            '完整数据、各阶段计时和逐帧记录见calibration/及validation/；标定Pareto前沿见pareto.json。']
    (e.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def video(e,limit=None):
    deployment=read(e.out/'deployment.json')
    if deployment['run_token']!=e.run_token or deployment['video_size']!=[e.width,e.height]:raise ValueError('Deployment scene/model/ROI/config mismatch')
    plan=deployment['plan']
    if any(e.cfg['reference']['size']/w['size']<e.cfg['constraints'].get('min_target_linear_scale',0) for w in plan['windows']):
        raise ValueError('Deployment violates minimum target pixel scale')
    if not covered_scope(plan['windows'],e.width,e.height,e.roi):raise ValueError('Invalid scope coverage')
    directory=e.out/('video' if limit is None else f'video_benchmark_{limit}');directory.mkdir(exist_ok=True)
    identity=digest(plan);path=directory/'state.json'
    state=read(path) if path.exists() else {'plan_digest':identity,'completed_frames':0,'detection_seconds':0.,'end_to_end_seconds':0.}
    if state['plan_digest']!=identity:raise ValueError('Video checkpoint policy mismatch')
    e.warmup();target=e.count if limit is None else min(limit,e.count)
    previous=state['end_to_end_seconds'];start=time.perf_counter();e.cap.set(cv2.CAP_PROP_POS_FRAMES,state['completed_frames'])
    for index in range(state['completed_frames'],target):
        ok,frame=e.cap.read()
        if not ok:raise RuntimeError(f'Decode failed at {index}; no skipping')
        pred,timing=e.measure(index,frame,plan['windows'])
        save(directory/f'{index:08d}.json',{'frame':index,'timestamp_s':index/e.fps,'detections':pred,'timing':timing})
        state['completed_frames']=index+1;state['detection_seconds']+=timing['full_detection_seconds']
        state['end_to_end_seconds']=previous+time.perf_counter()-start;save(path,state)
        if limit is not None and index==0:
            preview=e.roi.preview(frame) if e.roi is not None else frame.copy()
            for d in pred:cv2.polylines(preview,[np.array(d['points'],np.int32)],True,(0,255,0),2)
            cv2.imwrite(str(directory/'first_frame.jpg'),preview)
        if (index+1)%100==0:print(f'Video {index+1}/{target}',flush=True)
    with (directory/'detections.jsonl').open('w',encoding='utf-8') as handle:
        for i in range(target):handle.write(json.dumps(read(directory/f'{i:08d}.json'),ensure_ascii=False)+'\n')
    state['end_to_end_seconds']=previous+time.perf_counter()-start
    cost=read(e.out/'cost.json');state['calibration_plus_video_seconds']=cost['calibration_seconds']+state['end_to_end_seconds']
    state['complete_video']=state['completed_frames']==e.count
    state['protocol']='Sequential decode + full detection + per-frame outputs/checkpoints + JSONL consolidation; excludes model initialization/warmup/final state write.'
    save(path,state);return state
