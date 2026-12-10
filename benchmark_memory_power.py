"""Real-image predict GPU energy and memory comparison; isolated workers."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/memory_power_20261130'


def worker(name, batch):
    from prune_mobilenetv4_obb import YOLO, torch
    from evaluate_slimneck_four import RUNS
    import cv2
    import numpy as np
    import psutil
    import pynvml as nv
    torch.set_num_threads(4)
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    proc = psutil.Process()
    manifest = json.loads((ROOT / 'outputs/slimneck_trained_20261130/batch1_repeat/speed.json').read_text())
    images = [cv2.resize(cv2.imread(p), (640, 640)) for p in manifest['images']]
    rss_before_model = proc.memory_info().rss
    model = YOLO(str(ROOT / RUNS[name]))
    kwargs = dict(imgsz=640, device=0, half=False, quantize=None, conf=.3, verbose=False, batch=batch)
    offset = 0

    def predict():
        nonlocal offset
        result = model.predict(images[offset:offset + batch], **kwargs)
        assert len(result) == batch
        offset = (offset + batch) % len(images)
        del result

    start = time.perf_counter()
    while time.perf_counter() - start < 10:
        predict()
    torch.cuda.synchronize()
    assert next(model.model.parameters()).dtype == torch.float32
    rounds = []
    for repeat in range(3):
        rows = []
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                rows.append(dict(t=time.perf_counter(), power_w=nv.nvmlDeviceGetPowerUsage(handle)/1000,
                                 gpu_used_bytes=nv.nvmlDeviceGetMemoryInfo(handle).used,
                                 rss_bytes=proc.memory_info().rss,
                                 temperature_c=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                                 gpu_util=nv.nvmlDeviceGetUtilizationRates(handle).gpu))
                stop.wait(.1)

        torch.cuda.reset_peak_memory_stats()
        thread = threading.Thread(target=sample)
        thread.start()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        count = 0
        while time.perf_counter() - begin < 20:
            predict()
            count += batch
        torch.cuda.synchronize()
        end = time.perf_counter()
        stop.set()
        thread.join()
        times = np.array([row['t'] for row in rows])
        powers = np.array([row['power_w'] for row in rows])
        inside = (times > begin) & (times < end)
        grid = np.r_[begin, times[inside], end]
        watts = np.interp(grid, times, powers)
        joules = float(np.trapz(watts, grid))
        rounds.append(dict(round=repeat+1, seconds=end-begin, images=count,
                           throughput=count/(end-begin), ms_per_image=1000*(end-begin)/count,
                           gpu_average_w=joules/(end-begin), gpu_j_per_image=joules/count,
                           gpu_energy_j=joules, allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                           reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                           rss_peak_bytes=max(row['rss_bytes'] for row in rows),
                           board_memory_peak_bytes=max(row['gpu_used_bytes'] for row in rows),
                           samples=rows))
        print(name, batch, repeat+1, round(rounds[-1]['gpu_average_w'],2), 'W', flush=True)
    result = dict(model=name, weights=RUNS[name], batch=batch, precision='FP32', imgsz=640,
                  unique_images=len(images), warmup_seconds=10, sample_interval_s=.1,
                  rss_before_model_bytes=rss_before_model, rounds=rounds,
                  note='GPU board energy, includes desktop/background GPU use; excludes CPU/system power. Predict includes preprocessing/postprocessing, excludes image decode, slicing and tracking. RSS includes preloaded images and Python. 3 consecutive 20-second intervals after 10-second warmup; exploratory measurement, not thermal steady-state certification.')
    (OUT / f'{name}_b{batch}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--model')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--only-batch', type=int)
    parser.add_argument('--output', default=str(OUT))
    args = parser.parse_args()
    OUT = Path(args.output)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.model:
        worker(args.model, args.batch)
        return
    for batch in ([args.only_batch] if args.only_batch else (1, 16)):
        for name in ('yolo26s','mobilenetv4','pconv','slimneck'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--model', name, '--batch', str(batch), '--output', str(OUT)], check=True, cwd=ROOT)
    summaries=[]
    for path in sorted(OUT.glob('*_b*.json')):
        item=json.loads(path.read_text())
        rounds=item['rounds']
        seconds=sum(r['seconds'] for r in rounds)
        images=sum(r['images'] for r in rounds)
        energy=sum(r['gpu_energy_j'] for r in rounds)
        summaries.append(dict(model=item['model'],batch=item['batch'],gpu_w=energy/seconds,
                              j_per_image=energy/images,images_per_second=images/seconds,
                              allocated_peak_mib=max(r['allocated_peak_bytes'] for r in rounds)/2**20,
                              reserved_peak_mib=max(r['reserved_peak_bytes'] for r in rounds)/2**20,
                              rss_peak_mib=max(r['rss_peak_bytes'] for r in rounds)/2**20))
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__ == '__main__':
    main()
