"""Independent detection-only mixed-window experiment CLI."""
import argparse
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
from mixed_slice.core import read,save
from mixed_slice.engine import Engine
from mixed_slice.workflow import Search,validate,video,samples


def validate_config(c):
    if c['inference']['input_size']!=640:raise ValueError('This experiment requires input_size=640')
    if not 0<=c['overlap']<1:raise ValueError('Invalid overlap')
    if c['inference']['batch_size']<1 or c['inference']['max_det']<1:raise ValueError('Invalid batch/detection cap')
    if min(c['sampling']['calibration_frames'],c['sampling']['validation_frames'])<1:raise ValueError('Both splits need frames')
    if not 0<c['sampling']['validation_block_fraction']<1:raise ValueError('Invalid hold-out fraction')
    if c['quality']['center_error_px'] is not None and c['quality']['center_error_px']<0:raise ValueError('Invalid center threshold')
    for k in ['match_iou','quality_iou','retention','qualified_retention','per_frame_qualified_retention']:
        if not 0<c['quality'][k]<=1:raise ValueError(f'Invalid quality threshold: {k}')
    if c['benchmark']['repeats']<1 or c['benchmark']['warmup_batches']<1:raise ValueError('Warmup/repeats must be positive')
    if min(c['search']['snap_px'],c['search']['max_candidates'],c['search']['max_evaluations'],c['search']['max_seconds'])<=0:raise ValueError('Invalid search limits')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['calibrate','validate','run','all','smoke'])
    p.add_argument('--config',default='mixed_slices_config.json')
    p.add_argument('--layout',help='Frozen layout for run; defaults to deployment_layout.json')
    p.add_argument('--max-frames',type=int,help='Only for smoke video-output verification, never production skipping')
    args=p.parse_args();os.chdir(ROOT);cfg=read(args.config)
    if args.command=='smoke':
        cfg['output']+='_smoke'
        cfg['sampling'].update(calibration_frames=2,validation_frames=2)
        cfg['search'].update(max_candidates=2,max_evaluations=4,max_additions_per_size=1)
        cfg['benchmark'].update(warmup_batches=1,repeats=1)
    validate_config(cfg);start=time.perf_counter();e=Engine(cfg,cfg['output'])
    try:
        if args.command in ('calibrate','all','smoke'):
            if not (e.out/'layout.json').exists():
                e.warmup();Search(e).run()
            elapsed=time.perf_counter()-start
            path=e.out/'offline_cost.json';old=read(path) if path.exists() else {'total_seconds':0.,'sessions':[]}
            old['total_seconds']+=elapsed;old['sessions'].append({'command':'calibrate','seconds':elapsed,'includes':'model/video fingerprinting, initialization, samples, inference, search, output I/O'})
            save(path,old)
        if args.command in ('validate','all','smoke'):
            begin=time.perf_counter();result=validate(e);print(result,flush=True)
            path=e.out/'offline_cost.json';old=read(path) if path.exists() else {'total_seconds':0.,'sessions':[]}
            elapsed=time.perf_counter()-begin;old['total_seconds']+=elapsed
            old['sessions'].append({'command':'validate','seconds':elapsed});save(path,old)
            from summarize_mixed_slices import write_report
            write_report(e.out)
        if args.command in ('run','smoke'):
            layout=args.layout or str(e.out/'deployment_layout.json')
            if args.command=='run' and args.max_frames is not None:raise ValueError('--max-frames belongs to smoke only')
            print(video(e,layout,(args.max_frames or 3) if args.command=='smoke' else None),flush=True)
    finally:e.cap.release()


if __name__=='__main__':main()
