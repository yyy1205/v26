"""Supplementary stage timing and inactive-layer equivalence check, in memory only."""
from profile_model_components import *


def tensors(y):
    if isinstance(y, torch.Tensor):
        yield y
    elif isinstance(y, dict):
        for v in y.values():
            yield from tensors(v)
    elif isinstance(y, (tuple, list)):
        for v in y:
            yield from tensors(v)


def main():
    out = {}
    for name, path in WEIGHTS.items():
        model = YOLO(str(ROOT / path)).model.float().eval().cuda()
        model.fuse(verbose=False)
        reduced = deepcopy(model)
        reduced.model[0].backbone.layer5 = torch.nn.Identity()
        checks = []
        with torch.inference_mode():
            for size in (640, 960, 1280):
                x = torch.rand(1, 3, size, size, device='cuda')
                a, b = list(tensors(model(x))), list(tensors(reduced(x)))
                assert len(a) == len(b)
                equal = all(torch.equal(u, v) for u, v in zip(a, b))
                checks.append(dict(size=size, exact_equal=equal, tensors=len(a)))
                assert equal
        out[name] = dict(inactive_layer_checks=checks,
                         parameters_without_inactive_layer=sum(p.numel() for p in reduced.parameters()))
        del reduced
        if name == 'light_200':
            stages = {k: getattr(model.model[0].backbone, k) for k in ('conv0','layer1','layer2','layer3','layer4')}
            timings = []
            for batch in (1, 16):
                x = torch.rand(batch, 3, 640, 640, device='cuda')
                with torch.inference_mode():
                    for _ in range(30):
                        model(x)
                    torch.cuda.synchronize()
                    starts = {k: torch.cuda.Event(enable_timing=True) for k in stages}
                    ends = {k: torch.cuda.Event(enable_timing=True) for k in stages}
                    handles = []
                    samples = {k: [] for k in stages}
                    for k, m in stages.items():
                        handles.append(m.register_forward_pre_hook(lambda m,a,n=k: starts[n].record()))
                        handles.append(m.register_forward_hook(lambda m,a,b,n=k: ends[n].record()))
                    for _ in range(60):
                        model(x)
                        torch.cuda.synchronize()
                        for k in stages:
                            samples[k].append(starts[k].elapsed_time(ends[k]))
                    for h in handles:
                        h.remove()
                timings.append(dict(batch=batch, stages={k:stats(v) for k,v in samples.items()}))
            out[name]['backbone_timings'] = timings
        del model
        torch.cuda.empty_cache()
    (OUT/'audit.json').write_text(json.dumps(out, indent=2),encoding='utf-8')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
