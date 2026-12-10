"""Four independently initialized, five-arm experiments under one frozen protocol."""
import json,subprocess,sys,time,hashlib
from pathlib import Path
import pandas as pd
import motmetrics as mm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/four_segments_newroi_entry80_gt7'
GT=ROOT/'outputs/segment4_90_120_entry80/corrected_gt_v7/mota_corrected_v7.xml'
NAMES=['A_nms','B_ios_conf','C_ios_area','E_short_recovery','F_full_recovery']

def save(path,obj):path.write_text(json.dumps(obj,indent=2),encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'summary.json').exists(),'Completed results must be preserved'
    begun=time.time();completed=[];protocols=[];results={}
    for i in range(4):
        lo,hi=i*30,(i+1)*30;dest=OUT/f'segment{i+1}_{lo}_{hi}'
        save(OUT/'status.json',dict(active_segment=i+1,completed=completed,elapsed_seconds=time.time()-begun))
        if not (dest/'summary.json').exists():
            cmd=[sys.executable,'-u','run_segment2_ablation.py','--start-seconds',str(lo),'--end-seconds',str(hi),
                 '--startup-frames','10','--gt',str(GT),'--exclude-truncation','--out',str(dest)]
            print('START',i+1,flush=True)
            with (OUT/f'segment{i+1}.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        p=json.loads((dest/'protocol.json').read_text());s=json.loads((dest/'summary.json').read_text())
        assert list(s['results'])==NAMES
        assert all(v!='D_truncation' for v in p['variants'].values())
        for policy in p['policies'].values():assert policy['entry_boundary_px']==80 and policy['boundary_px']==60 and policy['startup_frames']==10
        assert p['gt_sha256']==hashlib.sha256(GT.read_bytes()).hexdigest()
        if protocols:
            for key in ['gt_sha256','roi_sha256','detector','tracker','policies','windows','reid_sha256','source_hashes']:
                assert p[key]==protocols[0][key],key
        protocols.append(p);results[f'segment{i+1}']=s
        with (dest/'report.log').open('w') as log:
            subprocess.run([sys.executable,'report_segment4_ablation.py','--out',str(dest)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        completed.append(i+1);print('COMPLETED SEGMENT',i+1,flush=True)
    mh=mm.metrics.create();overall={}
    metrics=['mota','idf1','num_switches','num_fragmentations','num_false_positives','num_misses']
    for name in NAMES:
        dfs=[pd.read_csv(OUT/f'segment{i+1}_{i*30}_{(i+1)*30}'/f'{name}_mot_events.csv',index_col=['FrameId','Event']) for i in range(4)]
        m=mh.compute_many(dfs,names=[f'segment{i+1}' for i in range(4)],metrics=metrics,generate_overall=True).loc['OVERALL'].to_dict()
        m['num_transfers']=sum(int((d.Type=='TRANSFER').sum()) for d in dfs);overall[name]=m
    save(OUT/'summary.json',dict(segments=results,overall=overall,frames=sum(p['frames'] for p in protocols),
         roi_sha256=protocols[0]['roi_sha256'],gt=str(GT),gt_sha256=protocols[0]['gt_sha256'],
         note='All segments independently initialized. Five arms; truncation excluded. Overall IDF1 computed with motmetrics across independent sequences.'))
    lines=['# Four segments: new ROI, entry80 / exit60, GT v7','',
           'Lightweight pruned model; slices1600, overlap20%; 8D; startup10; independent initialization per segment. Truncation scoring/filtering excluded.','']
    for label,groups in [(f'{i*30}-{(i+1)*30}s',results[f'segment{i+1}']['results']) for i in range(4)]+[('Overall',overall)]:
        lines += [f'## {label}','','|Group|MOTA %|IDF1 %|IDSW|TRANSFER|Frag|FP|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,m in groups.items():lines.append(f"|{name}|{100*m['mota']:.4f}|{100*m['idf1']:.4f}|{int(m['num_switches'])}|{m['num_transfers']}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|")
        lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    save(OUT/'status.json',dict(completed=completed,finished=True,elapsed_seconds=time.time()-begun))
    print('ALL COMPLETED',flush=True)

if __name__=='__main__':main()
