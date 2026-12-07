"""Reference-constrained scene-adaptive uniform slicing (detection only)."""
import argparse
import os
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.tmp-ultralytics-config'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tmp-matplotlib'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
from mixed_slice.core import read,save,file_id
from scene_slice.experiment import SceneEngine,calibrate,validate,video,report


def check(c):
    i=c['inference'];s=c['sampling'];q=c['constraints']
    if i['input_size']<=0 or i['input_size']%32:raise ValueError('Model input size must be a positive multiple of 32')
    if i['batch_size']<1 or i['max_det']<1:raise ValueError('Invalid batch/max_det')
    if not 0<=c['reference']['overlap_ratio']<1 or c['reference']['size']<1:raise ValueError('Invalid reference')
    if round(c['reference']['size']*c['reference']['overlap_ratio'])>=c['reference']['size']:raise ValueError('Reference overlap rounds to size')
    if min(s['calibration_frames'],s['validation_frames'])<1 or s['blocks']<3:raise ValueError('Invalid sample split')
    if not 0<s['validation_block_fraction']<1:raise ValueError('Invalid validation block fraction')
    for key in ['match_iou','min_reference_recovery','min_iou_median','min_iou_p10']:
        if not 0<q[key]<=1:raise ValueError('Invalid constraint '+key)
    if min(q['min_reference_instances'],q['min_local_reference_instances'])<1:raise ValueError('Invalid minimum sample count')
    if not 0<=q.get('min_target_linear_scale',0)<=1:raise ValueError('Target scale floor must be in [0,1] so reference fallback remains eligible')
    if min(c['benchmark']['repeats'],c['benchmark']['warmup_batches'])<1:raise ValueError('Invalid benchmark settings')
    automatic=c['candidates'].get('overlap_mode')=='reference_geometry'
    ratios=c['candidates'].get('overlap_mode')=='ratios'
    if ratios:
        values=c['candidates'].get('overlap_ratios',[])
        if not values or any(not 0<r<1 for r in values):raise ValueError('Overlap ratios must be in (0,1)')
    if not c['candidates']['sizes'] or (not automatic and not ratios and not c['candidates']['overlap_pixels']):raise ValueError('Empty candidate grid')
    if automatic:
        g=c['candidates']['geometry']
        if not g['quantiles'] or any(not 0<q<=1 for q in g['quantiles']):raise ValueError('Invalid geometry quantiles')
        if g['context_ratio']<0 or not isinstance(g['alignment_px'],int) or g['alignment_px']<1:raise ValueError('Invalid geometry context/alignment')
    minimum_overlap=c['candidates'].get('minimum_overlap_px',0)
    if minimum_overlap<0:raise ValueError('Invalid minimum overlap')
    if round(c['reference']['size']*c['reference']['overlap_ratio'])<minimum_overlap:raise ValueError('Reference overlap below required minimum')
    if any(v['overlap_px']<minimum_overlap for v in c['dual_scale_baseline']):raise ValueError('Baseline overlap below required minimum')
    for length in c['candidates']['sizes']:
        if not isinstance(length,int) or length<1:raise ValueError('Invalid candidate size')
        overlaps=([round(length*r) for r in values] if ratios else ([] if automatic else c['candidates']['overlap_pixels']))
        for overlap in overlaps:
            if not isinstance(length,int) or not isinstance(overlap,int) or not 0<=overlap<length:raise ValueError('Require integer 0<=O<L')
            if overlap<minimum_overlap:raise ValueError('Candidate overlap below required minimum')
    if c.get('roi') and c['roi']['mode']!='filter_only':raise ValueError('Scene strategy preserves original pixels: ROI mode must be filter_only')
    if len(c['spatial_grid'])!=2 or any(not isinstance(v,int) or v<0 for v in c['spatial_grid']):raise ValueError('Invalid spatial grid')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['calibrate','validate','run','benchmark-video','smoke'])
    p.add_argument('--config',default='scene_slices_config.json');p.add_argument('--frames',type=int,default=120,help='benchmark-video prefix length only')
    args=p.parse_args();os.chdir(ROOT);cfg=read(args.config)
    if args.command=='smoke':
        cfg['output']+='_smoke';cfg['sampling'].update(calibration_frames=2,validation_frames=2)
        if cfg['candidates'].get('overlap_mode')=='ratios':pass  # Keep all configured combinations; only reduce sampled frames.
        elif cfg['candidates'].get('overlap_mode')=='reference_geometry':cfg['candidates']['sizes']=[cfg['reference']['size'],800,1280]
        else:
            minimum=cfg['candidates'].get('minimum_overlap_px',0)
            cfg['candidates']={'sizes':[800,1280],'overlap_pixels':sorted({max(80,minimum),max(160,minimum)}),'minimum_overlap_px':minimum}
        cfg['benchmark'].update(warmup_batches=1,repeats=1)
    cfg['execution_scope']='smoke' if args.command=='smoke' else 'full'
    check(cfg)
    if args.frames<1:raise ValueError('--frames must be positive')
    cfg['application']={'name':'scene_uniform_v1','sources':{str(f.relative_to(ROOT)):file_id(f)['sha256']
                         for f in [ROOT/'scene_slices.py',*sorted((ROOT/'scene_slice').glob('*.py'))]}}
    init_start=time.perf_counter();e=SceneEngine(cfg,cfg['output']);init_elapsed=time.perf_counter()-init_start
    cost_path=e.out/'cost.json'
    cost=read(cost_path) if cost_path.exists() else {'calibration_seconds':0.,'validation_seconds':0.,'sessions':[]}
    pending_initialization=init_elapsed
    def phase(name,fn):
        nonlocal pending_initialization
        start=time.perf_counter();ok=False
        try:result=fn(e);ok=True;return result
        finally:
            elapsed=time.perf_counter()-start+pending_initialization;pending_initialization=0.
            cost[name+'_seconds']+=elapsed;cost['sessions'].append({'phase':name,'seconds':elapsed,'completed':ok})
            save(cost_path,cost)
    try:
        if args.command in ('calibrate','smoke'):phase('calibration',calibrate)
        if args.command in ('validate','smoke'):phase('validation',validate)
        if args.command in ('run','benchmark-video','smoke'):
            if not cost_path.exists():save(cost_path,cost)
            print(video(e,None if args.command=='run' else (3 if args.command=='smoke' else args.frames)),flush=True)
        report(e)
    finally:e.cap.release()
    print('Results:',e.out,flush=True)


if __name__=='__main__':main()
