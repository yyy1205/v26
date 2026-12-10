"""Measure accuracy and detection-stage speed in the same full-validation passes."""
import json
import time
from prune_mobilenetv4_obb import ROOT, YOLO, torch
from ultralytics.utils.torch_utils import get_flops


def warmup(model):
    model.model.to("cuda:0").float().eval()
    model.model.fuse(verbose=False)
    tensor = torch.zeros(16, 3, 640, 640, device="cuda:0", dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(20):
            model.model(tensor)
    torch.cuda.synchronize()


if __name__ == "__main__":
    torch.set_num_threads(4)
    output = ROOT / "outputs/pruning_200_comparison/joint_validation_batch16"
    output.mkdir(parents=True, exist_ok=True)
    report = dict(batch=16, imgsz=640, rect=False, precision="FP32", conf=0.001, iou=0.7,
                  warmup_batches=20, data=str(ROOT / "obb.yaml"),
                  device=torch.cuda.get_device_name(0),
                  timing_scope="Same pass as accuracy; CUDA-synchronized Ultralytics preprocess, inference and postprocess timers. Excludes disk loading, metric computation, model loading and warmup. Last batch may be smaller than 16.",
                  results=[])
    runs = {
        "baseline": "runs/obb/exp_yolo26s_baseline_200-2/weights/best.pt",
        "original": "runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt",
        "pruned_only": "runs/obb/prune_mobilenetv4_200_20/pruned.pt",
        "finetuned": "runs/obb/runs/obb/prune_mobilenetv4_200_20/finetune/weights/best.pt",
    }
    for name, path in runs.items():
        model = YOLO(str(ROOT / path))
        parameters = sum(p.numel() for p in model.model.parameters())
        flops = get_flops(model.model, 640)
        start = time.perf_counter()
        warmup(model)
        metrics = model.val(data=report["data"], imgsz=640, batch=16, device=0,
                            workers=0, quantize=None, rect=False, conf=0.001, iou=0.7,
                            plots=False, project=str(output), name=name)
        wall = time.perf_counter() - start
        speed = {k: float(v) for k, v in metrics.speed.items()}
        total = sum(speed[k] for k in ("preprocess", "inference", "postprocess"))
        row = dict(model=name, weights=str(ROOT / path), parameters_unfused=parameters,
                   gflops_640_unfused=flops,
                   metrics={k: float(v) for k, v in metrics.results_dict.items()},
                   speed_ms_per_image=speed, detection_ms_per_image=total,
                   detection_throughput_images_s=1000 / total,
                   validation_wall_seconds_including_setup_warmup_metrics=wall,
                   per_class_map50=metrics.box.ap50.tolist(),
                   per_class_map50_95=metrics.box.ap.tolist())
        report["results"].append(row)
        (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("COMPLETED " + json.dumps(row), flush=True)
        del model, metrics
        torch.cuda.empty_cache()
