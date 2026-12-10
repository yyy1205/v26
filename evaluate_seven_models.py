"""Seven-checkpoint comparison with common batch, full validation and real-image timing."""
import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/seven_models_20261130'
RUNS = {
    'yolo26s': 'runs/obb/exp_yolo26s_baseline_200-2/weights/best.pt',
    'mobilenetv4': 'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt',
    'mobilenetv4_pruned': 'runs/obb/prune_mobilenetv4_200_20/pruned.pt',
    'mobilenetv4_finetuned': 'runs/obb/runs/obb/prune_mobilenetv4_200_20/finetune/weights/best.pt',
    'slimneck': 'runs/obb/exp_mobilenetv4_slimneck_scratch200/weights/best.pt',
    'slimneck_pruned': 'runs/obb/prune_slimneck_200_20/pruned.pt',
    'slimneck_finetuned': 'runs/obb/prune_slimneck_200_20/finetune/weights/best.pt',
}


def worker(args):
    from prune_mobilenetv4_obb import YOLO, torch
    from thop import profile
    import cv2
    import numpy as np
    import yaml
    torch.set_num_threads(4)
    path = ROOT / RUNS[args.model]
    model = YOLO(str(path))
    stored = sum(p.numel() for p in model.model.parameters())
    # Older pruned MobileNet checkpoints still store the never-executed layer5.
    backbone = getattr(model.model.model[0], 'backbone', None)
    if backbone is not None and hasattr(backbone, 'layer5'):
        backbone.layer5 = torch.nn.Identity()
    active = sum(p.numel() for p in model.model.parameters())
    model.model.cuda().float().eval()
    model.model.fuse(verbose=False)
    cfg = yaml.safe_load((ROOT / 'obb.yaml').read_text(encoding='utf-8'))
    paths = sorted(p for p in (Path(cfg['path']) / cfg['val']).iterdir()
                   if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    if args.mode == 'probe':
        result = {}
        for batch in (32,64):
            try:
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    x = torch.zeros(batch,3,640,640,device='cuda')
                    for _ in range(3):
                        y = model.model(x)
                    torch.cuda.synchronize()
                    del x,y
                result[str(batch)] = dict(ok=True,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            except torch.cuda.OutOfMemoryError:
                result[str(batch)] = dict(ok=False)
            gc.collect()
            torch.cuda.empty_cache()
        (OUT/f'{args.model}_probe.json').write_text(json.dumps(result,indent=2))
        print('PROBE',args.model,result,flush=True)
        return

    result = dict(model=args.model,weights=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  parameters_stored=stored,parameters_active_unfused=active,
                  unused_parameters_removed_in_memory=stored-active,file_bytes=path.stat().st_size,
                  batch=args.batch,imgsz=640,precision='FP32',validation_images=len(paths),
                  image_manifest_sha256=hashlib.sha256('\n'.join(map(str,paths)).encode()).hexdigest())
    with torch.inference_mode():
        probe=deepcopy(model.model)
        macs,_=profile(probe,inputs=(torch.zeros(1,3,640,640,device='cuda'),),verbose=False)
        result['fused_gflops']=2*macs/1e9
        del probe
        x=torch.zeros(args.batch,3,640,640,device='cuda')
        for _ in range(20):
            y=model.model(x)
        del x,y
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    state={}
    batches=set()
    model.add_callback('on_val_end',lambda validator:state.update(seen=int(validator.seen)))
    hook=model.model.register_forward_pre_hook(lambda m,x:batches.add(int(x[0].shape[0])))
    saved=OUT/f'{args.model}.json'
    if saved.exists():
        previous=json.loads(saved.read_text())
        assert previous['sha256']==result['sha256'] and previous['batch']==args.batch
        result=previous
        hook.remove()
    else:
        metrics=model.val(data=str(ROOT/'obb.yaml'),imgsz=640,batch=args.batch,device=0,workers=0,
                          half=False,quantize=None,rect=False,conf=.001,iou=.7,plots=False,
                          project=str(OUT/'validation'),name=args.model,exist_ok=False)
        hook.remove()
        assert state['seen']==len(paths)
        result.update(metrics={k:float(v) for k,v in metrics.results_dict.items()},
                      validation_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      validation_observed_batches=sorted(batches),
                      validation_speed_ms={k:float(v) for k,v in metrics.speed.items()},
                      per_class=dict(indices=metrics.box.ap_class_index.tolist(),precision=metrics.box.p.tolist(),
                                     recall=metrics.box.r.tolist(),ap50=metrics.box.ap50.tolist(),ap50_95=metrics.box.ap.tolist()))
        saved.write_text(json.dumps(result,indent=2))
        print('VALIDATED',args.model,result['metrics'],flush=True)
        del metrics
    rng=np.random.default_rng(0)
    chosen=[paths[i] for i in rng.choice(len(paths),1024,replace=False)]
    images=[cv2.resize(cv2.imread(str(p)),(640,640)) for p in chosen]
    result['speed_image_manifest_sha256']=hashlib.sha256('\n'.join(map(str,chosen)).encode()).hexdigest()
    (OUT/'speed_images.txt').write_text('\n'.join(map(str,chosen)),encoding='utf-8')
    result.setdefault('predict_speed',{})
    for batch in ([args.speed_batch] if args.speed_batch else ([32,64] if args.batch==64 else [32])):
        if str(batch) in result['predict_speed']:
            raise FileExistsError(f'Speed for {args.model} batch={batch} already exists')
        kwargs=dict(imgsz=640,device=0,half=False,quantize=None,conf=.3,verbose=False,batch=batch)
        observed=set()
        hook=model.model.register_forward_pre_hook(lambda m,x:observed.add(int(x[0].shape[0])))
        for _ in range(30):
            pred=model.predict(images[:batch],**kwargs)
            del pred
        torch.cuda.synchronize()
        observed.clear()  # Exclude the predictor's internal batch=1 setup warmup.
        torch.cuda.reset_peak_memory_stats()
        samples=[]
        round_means=[]
        for repeat in range(3):
            order=np.random.default_rng(repeat).permutation(len(images))
            timings=[]
            for offset in range(0,len(images),batch):
                inputs=[images[i] for i in order[offset:offset+batch]]
                torch.cuda.synchronize()
                start=time.perf_counter()
                pred=model.predict(inputs,**kwargs)
                torch.cuda.synchronize()
                timings.append((time.perf_counter()-start)*1000)
                assert len(pred)==batch
                del pred
            samples.extend(timings)
            round_means.append(float(np.mean(timings)))
        hook.remove()
        assert observed=={batch},observed
        result['predict_speed'][str(batch)]=dict(mean_batch_ms=float(np.mean(samples)),
            mean_image_ms=float(np.mean(samples))/batch,images_s=1000*batch/float(np.mean(samples)),
            round_mean_batch_ms=round_means,p95_batch_ms=float(np.percentile(samples,95)),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,samples_batch_ms=samples,
            images_per_round=1024,rounds=3,warmup_batches=30)
        print('SPEED',args.model,batch,result['predict_speed'][str(batch)]['images_s'],flush=True)
        (OUT/f'{args.model}.json').write_text(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(RUNS))
    p.add_argument('--mode',default='evaluate')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--speed-batch',type=int)
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.model:
        worker(args)
        return
    for name in RUNS:
        if not (OUT/f'{name}_probe.json').exists():
            subprocess.run([sys.executable,__file__,'--model',name,'--mode','probe'],check=True,cwd=ROOT)
    probes={n:json.loads((OUT/f'{n}_probe.json').read_text()) for n in RUNS}
    batch=64 if all(r['64']['ok'] for r in probes.values()) else 32
    assert all(r[str(batch)]['ok'] for r in probes.values()),'No common supported batch'
    (OUT/'settings.json').write_text(json.dumps(dict(validation_batch=batch,probes=probes),indent=2))
    print('COMMON BATCH',batch,flush=True)
    for name in RUNS:
        extra=['--speed-batch',str(args.speed_batch)] if args.speed_batch else []
        subprocess.run([sys.executable,__file__,'--model',name,'--batch',str(batch)]+extra,check=True,cwd=ROOT)
    print('ALL SEVEN COMPLETE',flush=True)


if __name__=='__main__':
    main()
