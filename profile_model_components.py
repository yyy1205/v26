"""Read-only checkpoint audit: stored topology, inference operations and CUDA stage timings."""
import json
import os
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.tmp-ultralytics-config'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.tmp-matplotlib'))
import numpy as np
import torch
from thop import profile
from ultralytics import YOLO

OUT = ROOT / 'outputs/component_profile_20261125'
WEIGHTS = {
    'light_200': 'runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt',
    'pruned_finetuned': 'runs/obb/runs/obb/prune_mobilenetv4_200_20/finetune/weights/best.pt',
}


def group(i):
    return 'backbone' if i <= 3 else 'neck' if i < 18 else 'head'


def stats(values):
    return dict(mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)))


def inventory(model, size):
    x = torch.zeros(1, 3, size, size, device='cuda')
    probe = deepcopy(model)
    executed = set()
    handles = []
    for name, m in probe.named_modules():
        if list(m.parameters(recurse=False)):
            handles.append(m.register_forward_hook(lambda m, a, b, n=name: executed.add(n)))
    with torch.inference_mode():
        macs, _, tree = profile(probe, inputs=(x,), verbose=False, ret_layer_info=True)
    for h in handles:
        h.remove()
    rows = []
    for i, m in enumerate(model.model):
        rows.append(dict(index=i, module=type(m).__name__, group=group(i),
                         parameters=sum(p.numel() for p in m.parameters()),
                         gflops=2 * tree['model'][2][str(i)][0] / 1e9))
    unused = [dict(name=n, parameters=sum(p.numel() for p in m.parameters(recurse=False)))
              for n, m in model.named_modules()
              if list(m.parameters(recurse=False)) and n not in executed]
    details = []
    def walk(branch, prefix=''):
        for name, (ops, params, children) in branch.items():
            path = prefix + name
            details.append(dict(path=path, gflops=2 * ops / 1e9))
            walk(children, path + '.')
    walk(tree)
    del probe, x
    return dict(gflops=2 * macs / 1e9, layers=rows, inactive_parameter_modules=unused,
                inactive_parameters=sum(r['parameters'] for r in unused), operation_tree=details)


def benchmark(model, size, batch):
    x = torch.rand(batch, 3, size, size, device='cuda')
    with torch.inference_mode():
        for _ in range(30):
            model(x)
        torch.cuda.synchronize()
        plain, wall = [], []
        for _ in range(60):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            a.record()
            model(x)
            b.record()
            b.synchronize()
            plain.append(a.elapsed_time(b))
            wall.append((time.perf_counter() - t) * 1000)
        starts = [torch.cuda.Event(enable_timing=True) for _ in model.model]
        ends = [torch.cuda.Event(enable_timing=True) for _ in model.model]
        handles = []
        for i, m in enumerate(model.model):
            handles.append(m.register_forward_pre_hook(lambda m, a, j=i: starts[j].record()))
            handles.append(m.register_forward_hook(lambda m, a, b, j=i: ends[j].record()))
        layer_times = [[] for _ in model.model]
        staged = []
        for _ in range(60):
            model(x)
            torch.cuda.synchronize()
            staged.append(starts[0].elapsed_time(ends[-1]))
            for i in range(len(starts)):
                layer_times[i].append(starts[i].elapsed_time(ends[i]))
        for h in handles:
            h.remove()
    layers = [dict(index=i, group=group(i), **stats(v)) for i, v in enumerate(layer_times)]
    groups = {}
    for name in ('backbone', 'neck', 'head'):
        values = np.sum([layer_times[i] for i in range(len(layers)) if group(i) == name], axis=0)
        groups[name] = stats(values)
    return dict(size=size, batch=batch, whole_cuda=stats(plain), whole_wall=stats(wall),
                instrumented_cuda=stats(staged), groups=groups, layers=layers)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  threads=torch.get_num_threads(), precision='FP32', warmup=30, iterations=60,
                  partition='0-3 backbone; 4-17 neck (including SPPF/C2PSA); 18 OBB26 head',
                  notes=['Synthetic on-device tensors, no image IO/preprocessing/custom fusion/tracking.',
                         'THOP estimate, 2 operations per MAC; functional attention matmuls/decoding not fully counted.',
                         'Stored eval counts include both head branches; inference uses standard model.fuse(), removing one2many.',
                         'CUDA event stage times are instrumented stream intervals, not isolated kernel sums; hooks add overhead.',
                         'No checkpoint modified. Fixed GPU/FP32 results are not edge-device guarantees.'], models={})
    for name, relative in WEIGHTS.items():
        model = YOLO(str(ROOT / relative)).model.float().eval().cuda()
        assert len(model.model) == 19 and type(model.model[-1]).__name__ == 'OBB26'
        item = dict(weights=relative, bytes=(ROOT / relative).stat().st_size,
                    stored_parameters=sum(p.numel() for p in model.parameters()))
        item['stored_640'] = inventory(model, 640)
        model.fuse(verbose=False)
        item['inference_parameters'] = sum(p.numel() for p in model.parameters())
        item['inference_640'] = inventory(model, 640)
        item['benchmarks'] = []
        for size, batch in ((640, 1), (640, 16), (960, 1), (1280, 1)):
            row = benchmark(model, size, batch)
            item['benchmarks'].append(row)
            print(json.dumps(dict(model=name, size=size, batch=batch, whole=row['whole_cuda'], groups=row['groups'])), flush=True)
        result['models'][name] = item
        (OUT / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        del model
        torch.cuda.empty_cache()
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
