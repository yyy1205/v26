"""Full validation of trained DWConv and MobileNetV4 baseline under identical settings."""
import hashlib
import json
import time
import yaml
from validate_models_joint import ROOT, YOLO, torch, warmup
from ultralytics.utils.torch_utils import get_flops


def main():
    torch.set_num_threads(4)
    output=ROOT/'outputs/dwconv_revalidation_batch16'
    output.mkdir(parents=True,exist_ok=True)
    if (output/'results.json').exists():
        raise FileExistsError('Existing results; refusing to overwrite')
    cfg=yaml.safe_load((ROOT/'obb.yaml').read_text(encoding='utf-8'))
    source=__import__('pathlib').Path(cfg['path'])/cfg['val']
    images=sorted(p for p in source.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    report=dict(batch=16,imgsz=640,rect=False,precision='FP32',conf=0.001,iou=0.7,
        data=str(ROOT/'obb.yaml'),validation_images_available=len(images),
        image_manifest_sha256=hashlib.sha256('\n'.join(str(p) for p in images).encode()).hexdigest(),
        device=torch.cuda.get_device_name(),class_names=cfg['names'],warmup_batches=20,
        note='Full validation; no training. Detection throughput excludes IO, metrics, warmup and setup. P/R are validator-selected operating point, not fixed confidence=0.3.',results=[])
    (output/'images.txt').write_text('\n'.join(str(p) for p in images),encoding='utf-8')
    runs={'dwconv':'runs/obb/exp_yolo26_mobilenetv4_dwdown/weights/best.pt',
          'mobilenetv4':'runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt'}
    for name,path in runs.items():
        model=YOLO(str(ROOT/path))
        params=sum(p.numel() for p in model.model.parameters())
        flops=get_flops(model.model,640)
        warmup(model)
        batches=[]
        validation_state={}
        model.add_callback('on_val_end',lambda validator:validation_state.update(seen=int(validator.seen)))
        handle=model.model.register_forward_pre_hook(lambda m,x:batches.append(int(x[0].shape[0])))
        started=time.perf_counter()
        metrics=model.val(data=str(ROOT/'obb.yaml'),imgsz=640,batch=16,device=0,
            workers=0,half=False,quantize=None,rect=False,conf=0.001,iou=0.7,
            plots=False,project=str(output),name=name,exist_ok=False)
        handle.remove()
        elapsed=time.perf_counter()-started
        speed={k:float(v) for k,v in metrics.speed.items()}
        total=sum(speed[k] for k in ('preprocess','inference','postprocess'))
        # Validator may perform an extra warmup forward; image count comes from validator.seen.
        seen=validation_state['seen']
        assert seen==len(images),(seen,len(images))
        row=dict(model=name,weights=str(ROOT/path),evaluated_images=seen,
            observed_forward_batches=sorted(set(batches)),parameters_unfused=params,gflops_640_unfused=flops,
            metrics={k:float(v) for k,v in metrics.results_dict.items()},speed_ms_per_image=speed,
            detection_ms_per_image=total,detection_throughput_images_s=1000/total,
            validation_wall_seconds=elapsed,per_class_indices=metrics.box.ap_class_index.tolist(),
            per_class_precision=metrics.box.p.tolist(),per_class_recall=metrics.box.r.tolist(),
            per_class_map50=metrics.box.ap50.tolist(),per_class_map50_95=metrics.box.ap.tolist())
        report['results'].append(row)
        (output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('COMPLETED '+json.dumps(row),flush=True)
        del model,metrics
        torch.cuda.empty_cache()


if __name__=='__main__':main()
