"""Full validation and synchronized detector-stage timing for seven models x four batches."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from evaluate_seven_models import ROOT, RUNS

OUT=ROOT/'outputs/seven_full_batches'
BATCHES=(1,8,16,32)


def worker(name,batch):
    from prune_mobilenetv4_obb import YOLO,torch
    import yaml
    torch.set_num_threads(4)
    destination=OUT/f'{name}_b{batch}.json'
    if destination.exists():
        raise FileExistsError(destination)
    path=ROOT/RUNS[name]
    model=YOLO(str(path))
    backbone=getattr(model.model.model[0],'backbone',None)
    if backbone is not None and hasattr(backbone,'layer5'):
        backbone.layer5=torch.nn.Identity()
    model.model.cuda().float().eval().fuse(verbose=False)
    with torch.inference_mode():
        x=torch.zeros(batch,3,640,640,device='cuda')
        for _ in range(30):
            y=model.model(x)
        del x,y
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cfg=yaml.safe_load((ROOT/'obb.yaml').read_text(encoding='utf-8'))
    paths=sorted(p for p in (Path(cfg['path'])/cfg['val']).iterdir()
                 if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    state={}
    sizes={}
    def on_start(validator):
        torch.cuda.reset_peak_memory_stats()
    def on_batch_end(validator):
        size=int(validator.batch_i)  # Record completed validation batches, not setup forwards.
        state['last_batch_index']=size
    def on_end(validator):
        state['seen']=int(validator.seen)
    model.add_callback('on_val_start',on_start)
    model.add_callback('on_val_batch_end',on_batch_end)
    model.add_callback('on_val_end',on_end)
    hook=model.model.register_forward_pre_hook(lambda m,x:sizes.__setitem__(int(x[0].shape[0]),sizes.get(int(x[0].shape[0]),0)+1))
    start=time.perf_counter()
    metrics=model.val(data=str(ROOT/'obb.yaml'),imgsz=640,batch=batch,device=0,
                      workers=0,half=False,quantize=None,rect=False,conf=.001,iou=.7,
                      plots=False,project=str(OUT/'validation'),name=f'{name}_b{batch}',exist_ok=False)
    wall=time.perf_counter()-start
    hook.remove()
    assert state['seen']==len(paths)==6003,state
    speed={k:float(v) for k,v in metrics.speed.items()}
    detector_ms=sum(speed[k] for k in ('preprocess','inference','postprocess'))
    row=dict(model=name,batch=batch,weights=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             images=state['seen'],validation_batches=state['last_batch_index']+1,
             manifest_sha256=hashlib.sha256('\n'.join(map(str,paths)).encode()).hexdigest(),
             imgsz=640,precision='FP32',rect=False,conf=.001,iou=.7,warmup_batches=30,
             device=torch.cuda.get_device_name(),torch_version=torch.__version__,
             metrics={k:float(v) for k,v in metrics.results_dict.items()},
             speed_ms_per_image=speed,detector_ms_per_image=detector_ms,
             detector_images_s=1000/detector_ms,inference_images_s=1000/speed['inference'],
             validation_wall_s=wall,validation_wall_images_s=len(paths)/wall,
             allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
             reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20,
             observed_forward_batch_counts=sizes,
             per_class=dict(indices=metrics.box.ap_class_index.tolist(),p=metrics.box.p.tolist(),
                            r=metrics.box.r.tolist(),ap50=metrics.box.ap50.tolist(),ap50_95=metrics.box.ap.tolist()),
             timing_scope='Synchronized validator preprocess+inference+postprocess, excludes loading, metric computation and setup. Wall time separately includes these overheads. One full-dataset pass per model/batch, no repeated-pass confidence intervals.')
    destination.write_text(json.dumps(row,indent=2),encoding='utf-8')
    print('COMPLETED '+json.dumps({k:row[k] for k in ['model','batch','metrics','detector_ms_per_image','detector_images_s','allocated_peak_mib']}),flush=True)


def report():
    labels=['YOLO26s','MobileNetV4','MobileNetV4 仅剪枝','MobileNetV4 剪枝＋微调','SlimNeck','SlimNeck 仅剪枝','SlimNeck 剪枝＋微调']
    rows=[json.loads((OUT/f'{n}_b{b}.json').read_text()) for b in BATCHES for n in RUNS]
    assert len({r['manifest_sha256'] for r in rows})==1
    lines=['# 七模型完整验证集、多批次统一评测','',
           '每组均独立进程运行完整 6003 张验证图片，7 模型 × batch=1、8、16、32，共 28 组。RTX 4060 Ti 16GB、FP32、640×640、rect=False、conf=0.001、IoU=0.7、workers=0；预热 30 批。',
           'P/R 为验证器选择的工作点；精度与速度来自同一轮完整验证。每组只跑一遍完整验证，没有跨轮置信区间；各批次轮换模型顺序，但无法完全排除系统状态变化。',
           '检测阶段耗时=CUDA 同步计时的预处理＋推理＋后处理；不含读图、指标计算和初始化。验证总墙钟时间另外记录，不能当作部署推理速度。不得与之前 predict 调用计时直接拼接比较。最后不足整批的图片也参与统计。',
           'MiB 为 PyTorch 峰值 allocated，不包括全部 CUDA 上下文或整机内存。旧权重未调用 layer5 仅在内存中移除，原始权重不变。','']
    for b in BATCHES:
        lines += [f'## batch={b}','', '|模型|P %|R %|mAP50 %|mAP50–95 %|推理 ms/张|检测阶段 ms/张|张/s|峰值显存 MiB|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label,n in zip(labels,RUNS):
            r=next(r for r in rows if r['model']==n and r['batch']==b)
            v=[100*r['metrics'][k] for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)')]
            v += [r['speed_ms_per_image']['inference'],r['detector_ms_per_image'],r['detector_images_s'],r['allocated_peak_mib']]
            lines.append('|'+label+'|'+'|'.join(f'{x:.3f}' for x in v)+'|')
    lines+=['','## 吞吐量汇总（张/s）','','|模型|batch=1|batch=8|batch=16|batch=32|','|---|---:|---:|---:|---:|']
    for label,n in zip(labels,RUNS):
        lines.append('|'+label+'|'+'|'.join(f"{next(r for r in rows if r['model']==n and r['batch']==b)['detector_images_s']:.2f}" for b in BATCHES)+'|')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('REPORT COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(RUNS))
    p.add_argument('--batch',type=int,choices=BATCHES)
    p.add_argument('--report-only',action='store_true')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        report(); return
    if args.model:
        worker(args.model,args.batch); return
    for i,b in enumerate(BATCHES):
        names=list(RUNS)
        names=names[i:]+names[:i]
        for name in names:
            if (OUT/f'{name}_b{b}.json').exists():
                continue
            subprocess.run([sys.executable,__file__,'--model',name,'--batch',str(b)],check=True,cwd=ROOT)
    report()


if __name__=='__main__':main()
