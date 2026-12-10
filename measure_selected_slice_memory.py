"""Memory audit of the selected full pipeline; no cached predictions."""
import json
import os
import subprocess
import threading
import time
from pathlib import Path
import psutil
from prune_mobilenetv4_obb import torch
from mixed_slice.engine import Engine, sync

out = Path('outputs/selected_1600_r25_memory')
out.mkdir(parents=True, exist_ok=True)
p = json.loads(Path('outputs/extended_1440_1600_full_pipeline_100/protocol.json').read_text(encoding='utf-8'))
samples = []
stop = threading.Event()
proc = psutil.Process(os.getpid())
def gpu_used():
    try:
        return float(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits'], creationflags=0x08000000).decode().strip())
    except Exception:
        return None
baseline_gpu = gpu_used()
def monitor():
    while not stop.is_set():
        samples.append({'time':time.time(), 'rss_bytes':proc.memory_info().rss, 'device_used_mib':gpu_used()})
        stop.wait(.2)
t = threading.Thread(target=monitor, daemon=True)
t.start()
torch.set_num_threads(4)
e = Engine(p['config'], out/'engine')
e.warmup()
sync()
startup = {'allocated_bytes':torch.cuda.max_memory_allocated(), 'reserved_bytes':torch.cuda.max_memory_reserved()}
torch.cuda.reset_peak_memory_stats()
rows=[]
for i, frame_id in enumerate(p['frames']):
    frame=e.frame(frame_id)
    pred=e.detect(frame_id,frame,p['schemes']['L1600_R25'],cached=False)
    sync()
    rows.append({'frame':frame_id,'detections':len(pred),'allocated_bytes':torch.cuda.memory_allocated(), 'reserved_bytes':torch.cuda.memory_reserved(), 'rss_bytes':proc.memory_info().rss})
    if (i+1)%20==0: print(f'completed {i+1}/100', flush=True)
result={'scheme':'L1600_R25','config':p['config'],'frames':len(rows),'startup_peak':startup,
        'steady_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'steady_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'device_total_bytes':torch.cuda.get_device_properties(0).total_memory,
        'device_name':torch.cuda.get_device_name(0),'baseline_device_used_mib':baseline_gpu,
        'rss_peak_windows_bytes':getattr(proc.memory_info(),'peak_wset',None),
        'notes':['CUDA allocated/reserved peaks are exact allocator high-water marks; device-wide use sampled and includes other apps.',
                 'Single process, 100 original frames, full postprocessing, no tracker/ReID, batch8 FP32 input640.',
                 'RSS includes Python/PyTorch, CPU decode, ROI and postprocessing; not a Jetson RAM measurement.'], 'frames_detail':rows}
stop.set();t.join();e.cap.release()
result['samples']=samples
result['sampled_peak_device_used_mib']=max(s['device_used_mib'] for s in samples if s['device_used_mib'] is not None)
result['sampled_peak_rss_bytes']=max(s['rss_bytes'] for s in samples)
(out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['config','frames_detail','samples']},indent=2),flush=True)
