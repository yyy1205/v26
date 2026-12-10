"""Scene2: validate two short runs, then run five independent45s/five-arm ablations."""
import json,hashlib,subprocess,sys,time,shutil
from pathlib import Path
import pandas as pd,motmetrics as mm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/scene2_0193_five_segments_entry80'
CONFIG=ROOT/'configs/scene2_0193_experiment.json'
GT=Path(r'E:\DJI\9\mota02.xml')
NAMES=['A_nms','B_ios_conf','C_ios_area','E_short_recovery','F_full_recovery']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,o):p.write_text(json.dumps(o,indent=2),encoding='utf-8')
def execute(folder,lo,hi,config=CONFIG,gt=GT):
    if (folder/'summary.json').exists():return
    cmd=[sys.executable,'-u','run_segment2_ablation.py','--config',str(config),'--gt',str(gt),
         '--start-seconds',str(lo),'--end-seconds',str(hi),'--startup-frames','10','--exclude-truncation','--out',str(folder)]
    with folder.with_suffix('.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
def verify(folder):
    p=read(folder/'protocol.json');s=read(folder/'summary.json')
    assert p['video_size']==[3840,2160] and p['fps']==25
    assert list(s['results'])==NAMES and set(p['variants'].values())=={'A_nms','B_ios_conf','C_ios_area'}
    assert p['tracker']['track_buffer']==120
    for policy in p['policies'].values():
        assert policy['entry_boundary_px']==80 and policy['boundary_px']==60 and policy['startup_frames']==10
        assert len(policy['custom_exit_regions'])==4
    digests={};counts={}
    for name in NAMES:
        count=0;digest=hashlib.sha256()
        for line in (folder/f'{name}.jsonl').open():
            r=json.loads(line);assert r['frame']==p['start_frame']+count
            a=r['audit'];assert a['truncated']==a['rejected']==a['stitched_pairs']==0
            assert not any('_is_trunc' in d for d in r['detections'])
            digest.update(json.dumps(r['detections'],sort_keys=True).encode());count+=1
        assert count==p['frames'];digests[name]=digest.hexdigest();counts[name]=count
    assert digests['C_ios_area']==digests['E_short_recovery']==digests['F_full_recovery']
    result=dict(passed=True,frames=p['frames'],checked_arm_frames=sum(counts.values()),truncation_executed=False,
                identical_C_E_F_detections=True,four_exit_regions_loaded=True)
    save(folder/'verification.json',result);return p,s,result
def report(folder):
    with (folder/'report.log').open('w') as log:
        subprocess.run([sys.executable,'report_segment4_ablation.py','--out',str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'summary.json').exists(),'Preserve completed experiment'
    begun=time.time();save(OUT/'status.json',dict(stage='short_tests',completed=[]))
    start=ROOT/'outputs/scene2_0193_test_start'
    assert (start/'summary.json').exists(),'Wait for running startup test to finish'
    _,_,v0=verify(start)
    gate=ROOT/'outputs/scene2_0193_test_exit';print('EXIT TEST START',flush=True);execute(gate,12,16)
    _,_,v1=verify(gate)
    evidence={k:[e for e in read(gate/f'{k}_recovery_events.json') if e['type']=='custom_exit_confirmed'] for k in NAMES[-2:]}
    assert all(evidence.values()),'Real exit confirmation not observed; diagnose before full run'
    save(OUT/'preflight.json',dict(passed=True,startup_test=v0,exit_test=v1,real_exit_evidence=evidence,
         unit_tests='outputs/scene2_0193_unit_tests.log',unit_test_count=20))
    report(start);report(gate);print('SHORT TESTS PASSED',flush=True)
    inputs=OUT/'inputs';inputs.mkdir(exist_ok=True);cfg=read(CONFIG)
    for key,source in [('roi',Path(cfg['roi']['path'])),('exits',Path(cfg['exit_annotations'])),('gt',GT)]:
        target=inputs/source.name
        if target.exists():assert target.read_bytes()==source.read_bytes()
        else:shutil.copy2(source,target)
        if key=='roi':cfg['roi']['path']=str(target)
        elif key=='exits':cfg['exit_annotations']=str(target)
        else:frozen_gt=target
    frozen_config=inputs/'config.json';save(frozen_config,cfg)
    completed=[];protocols=[];results={};validation={}
    for i in range(5):
        lo,hi=i*45,(i+1)*45;folder=OUT/f'segment{i+1}_{lo}_{hi}'
        save(OUT/'status.json',dict(stage='full_experiment',active_segment=i+1,completed=completed,elapsed_seconds=time.time()-begun))
        print('START SEGMENT',i+1,flush=True);execute(folder,lo,hi,frozen_config,frozen_gt)
        p,s,v=verify(folder);assert p['frames']==1125
        if protocols:
            for key in ['gt_sha256','roi_sha256','detector','tracker','policies','windows','reid_sha256','source_hashes','exit_annotations_sha256']:
                assert p[key]==protocols[0][key],key
        protocols.append(p);results[f'segment{i+1}']=s;validation[f'segment{i+1}']=v
        report(folder);completed.append(i+1);print('COMPLETED SEGMENT',i+1,flush=True)
    overall={};mh=mm.metrics.create();metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses']
    for name in NAMES:
        dfs=[pd.read_csv(OUT/f'segment{i+1}_{i*45}_{(i+1)*45}'/f'{name}_mot_events.csv',index_col=['FrameId','Event']) for i in range(5)]
        m=mh.compute_many(dfs,names=list(results),metrics=metrics,generate_overall=True).loc['OVERALL'].to_dict()
        m['num_transfers']=sum(int((d.Type=='TRANSFER').sum()) for d in dfs);overall[name]=m
    save(OUT/'summary.json',dict(segments=results,overall=overall,frames=5625,config=str(frozen_config),gt=str(frozen_gt),
        note='Five independent45s segments. Original scene2 GT; provided ROI; four explicit exit regions; entry80/exit60; startup10;120-frame Lost buffer; truncation disabled.'))
    save(OUT/'verification.json',dict(passed=True,identical_protocol_across_segments=True,segments=validation))
    lines=['# Scene2: five45s segments, five ablation arms','',
        'Lightweight pruned detector;1600 slices,20% overlap;8D;entry80/exit60;four user-designated exits;startup10;Lost120 frames. Independent initialization. No truncation scoring/filtering. Scene2 original GT and ROI snapshots in inputs.','']
    for label,groups in [(f'{i*45}-{(i+1)*45}s',results[f'segment{i+1}']['results']) for i in range(5)]+[('Overall',overall)]:
        lines += [f'## {label}','','|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,m in groups.items():lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
        lines.append('')
    lines+=['## Details','']+[f'- [{i*45}-{(i+1)*45}s: recovery audit and images](segment{i+1}_{i*45}_{(i+1)*45}/REPORT.md)' for i in range(5)]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(OUT/'status.json',dict(stage='complete',completed=completed,finished=True,elapsed_seconds=time.time()-begun));print('ALL COMPLETED',flush=True)
if __name__=='__main__':main()
