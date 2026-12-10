"""Compare original and fine-tuned pruned checkpoints at batch 1, FP32, 640."""
import json
import argparse
import time
from pathlib import Path

from prune_mobilenetv4_obb import ROOT, YOLO, torch
import cv2
import numpy as np
import yaml
from ultralytics.utils.torch_utils import get_flops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", default=str(ROOT / "runs/obb/exp_yolo26_mobilenetv4/weights/best.pt"))
    parser.add_argument("--candidate", default=str(ROOT / "runs/obb/prune_mobilenetv4_20/finetune/weights/best.pt"))
    parser.add_argument("--output", default=str(ROOT / "outputs/pruning_comparison"))
    parser.add_argument("--finetuned")
    parser.add_argument("--baseline")
    parser.add_argument("--images", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT / "obb.yaml").read_text(encoding="utf-8"))
    paths = sorted(p for p in (Path(cfg["path"]) / cfg["val"]).iterdir()
                   if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if not 0 < args.images <= len(paths) or args.rounds < 1:
        parser.error("Invalid image count or rounds")
    if args.batch < 1 or args.images % args.batch or 32 % args.batch:
        parser.error("Batch must divide both image count and 32")
    rng = np.random.default_rng(args.seed)
    paths = [paths[i] for i in rng.choice(len(paths), args.images, replace=False)]
    images = [cv2.resize(cv2.imread(str(p)), (640, 640)) for p in paths]
    models = {
        "original": YOLO(args.original),
        "candidate": YOLO(args.candidate),
    }
    if args.finetuned:
        models["finetuned"] = YOLO(args.finetuned)
    if args.baseline:
        models["baseline"] = YOLO(args.baseline)
    sizes = {name: dict(parameters=sum(p.numel() for p in model.model.parameters()),
                        gflops_640=get_flops(model.model, 640)) for name, model in models.items()}
    kwargs = dict(imgsz=640, device=0, quantize=None, conf=0.3, verbose=False, batch=args.batch)
    observed_batches = {}
    for name, model in models.items():
        observed = set()
        hook = model.model.register_forward_pre_hook(lambda module, inputs, seen=observed: seen.add(int(inputs[0].shape[0])))
        for i in range(30):
            indices = [(i * args.batch + j) % len(images) for j in range(args.batch)]
            results = model.predict([images[j] for j in indices], **kwargs)
            assert len(results) == args.batch
        hook.remove()
        assert args.batch in observed, f"Requested batch not observed: {observed}"
        observed_batches[name] = sorted(observed)
    samples = {name: [] for name in models}
    core = {name: [] for name in models}
    round_means = {name: [] for name in models}
    for r in range(args.rounds):
        order = rng.permutation(len(images))
        # Rotate model order every 32 images to reduce drift and fixed-order bias.
        for offset in range(0, len(order), 32):
            names = list(models)
            shift = (r + offset // 32) % len(names)
            names = names[shift:] + names[:shift]
            for name in names:
                for batch_offset in range(offset, offset + 32, args.batch):
                    batch_images = [images[i] for i in order[batch_offset:batch_offset + args.batch]]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    results = models[name].predict(batch_images, **kwargs)
                    torch.cuda.synchronize()
                    samples[name].append(1000 * (time.perf_counter() - start))
                    core[name].append(results[0].speed["inference"])
        for name in models:
            round_means[name].append(float(np.mean(samples[name][-(len(images) // args.batch):])) / args.batch)
        print(f"Round {r + 1}/{args.rounds} complete", flush=True)
    report = dict(device=torch.cuda.get_device_name(0), imgsz=640, batch=args.batch, precision="FP32",
                  observed_forward_batches=observed_batches,
                  weights=dict(original=str(Path(args.original).resolve()), candidate=str(Path(args.candidate).resolve())),
                  warmup=30, seed=args.seed, rounds=args.rounds, unique_images=len(images),
                  iterations_per_model=len(images) // args.batch * args.rounds,
                  image_predictions_per_model=len(images) * args.rounds, images=[str(p) for p in paths],
                  note="Alternating model order; decoded images resized to square. Predict wall time includes preprocessing, inference, postprocessing and Python overhead; excludes image decoding and tracking.", results=[])
    if args.finetuned:
        report["weights"]["finetuned"] = str(Path(args.finetuned).resolve())
    if args.baseline:
        report["weights"]["baseline"] = str(Path(args.baseline).resolve())
    for name in models:
        batch_values = samples[name]
        values = np.asarray(batch_values) / args.batch
        report["results"].append(dict(model=name, mean_ms=float(np.mean(values)),
                                      mean_batch_ms=float(np.mean(batch_values)),
                                      **sizes[name],
                                      round_mean_ms=round_means[name],
                                      median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                                      inference_ms=float(np.mean(core[name])), fps=1000 / float(np.mean(values))))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "timing_samples.json").write_text(json.dumps(dict(predict_batch_ms=samples, inference_per_image_ms=core)), encoding="utf-8")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
