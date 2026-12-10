"""Train experiment A and retain independent, reproducible comparison artifacts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import contextlib
import hashlib
import json
import logging
import shutil
import sys
import time
import traceback
from datetime import datetime
import torch
from ultralytics import YOLO
from ultralytics.utils import YAML, LOGGER


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)
        self.log.flush()
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    os.chdir(ROOT)
    baseline = ROOT / 'runs/obb/exp_yolo26_mobilenetv4/args.yaml'
    architecture = ROOT / 'ultralytics/cfg/models/26/yolo26-mobilenetv4-gsconv-a-obb.yaml'
    # Reuse actual saved baseline settings, rather than assuming script defaults
    # match the historical run. YAML construction follows baseline initialization;
    # the trained baseline best.pt is NOT loaded into this ablation.
    settings = YAML.load(baseline)
    run = ROOT / 'runs/obb' / ('exp_yolo26_mobilenetv4_gsconv_A_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    settings.pop('save_dir', None)
    settings.update(model=str(architecture), project=str(run.parent), name=run.name,
                    exist_ok=True, resume=False, save=True, plots=True)
    sources = run / 'experiment_sources'
    sources.mkdir()
    files = [baseline, architecture, Path(__file__), ROOT/'ultralytics/nn/extra/gsconv.py',
             ROOT/'ultralytics/cfg/models/26/yolo26-mobilenetv4-obb.yaml',
             ROOT/'ultralytics/nn/extra/MoblieNetV4.py', Path(settings['data'])]
    manifest = {'experiment':'A: only neck downsampling layers 12 and 15 Conv -> GSConv',
                'initialization':'YOLO(YAML), same entry-point initialization as baseline; no best.pt transfer',
                'activation':'project SiLU, not reference YOLOv5 Mish',
                'baseline_results':str(baseline.parent/'results.csv'),
                'python':sys.version, 'torch':torch.__version__,
                'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'sources':[]}
    for index, source in enumerate(files):
        dest=sources/f'{index}_{source.name}'
        shutil.copy2(source,dest)
        manifest['sources'].append({'original':str(source),'snapshot':dest.name,
                                   'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    if (baseline.parent/'results.csv').exists():
        shutil.copy2(baseline.parent/'results.csv',sources/'baseline_results.csv')
    YAML.save(run/'requested_args.yaml',settings)
    (run/'experiment.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Experiment A output: {run}')
    started=time.perf_counter()
    status={'status':'running','started_at':datetime.now().isoformat()}
    try:
        with (run/'console.log').open('w',encoding='utf-8') as log:
            handler=logging.StreamHandler(log)
            LOGGER.addHandler(handler)
            try:
                with contextlib.redirect_stdout(Tee(sys.stdout,log)), contextlib.redirect_stderr(Tee(sys.stderr,log)):
                    model=YOLO(str(architecture))
                    model.train(**settings)
                    metrics=getattr(model,'metrics',None)
                    if metrics is not None:
                        (run/'final_metrics.json').write_text(json.dumps(metrics.results_dict,default=str,indent=2),encoding='utf-8')
            except BaseException:
                traceback.print_exc(file=log)
                raise
            finally:
                LOGGER.removeHandler(handler)
        status['status']='finished'
    except BaseException as exc:
        status.update(status='interrupted_or_failed',error=repr(exc))
        raise
    finally:
        status.update(ended_at=datetime.now().isoformat(),wall_seconds=time.perf_counter()-started)
        (run/'run_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Results retained in: {run}')


if __name__=='__main__':
    main()
