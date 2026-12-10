"""Physically prune MobileNetV4 UIB hidden channels, with topology-preserving fine-tuning."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".tmp-ultralytics-config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tmp-matplotlib"))

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.nn.extra.MoblieNetV4 import UniversalInvertedBottleneckBlock


class PrunedOBBTrainer(OBBTrainer):
    """Keep the serialized topology instead of rebuilding the unpruned YAML."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if not isinstance(weights, nn.Module):
            raise ValueError("Fine-tuning requires a serialized pruned model; pretrained=False is unsupported.")
        model = deepcopy(weights).float()
        if model.model[-1].nc != self.data["nc"]:
            raise ValueError("Dataset class count must match the checkpoint.")
        if hasattr(model, "criterion"):
            model.criterion = None
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return model


def slice_conv(conv, keep, axis):
    """Slice output, input, or matched depthwise channels of an existing Conv2d."""
    if axis == "depthwise":
        if not (conv.groups == conv.in_channels == conv.out_channels):
            raise ValueError("Expected multiplier-one depthwise convolution")
        conv.in_channels = conv.out_channels = conv.groups = len(keep)
        dim = 0
    elif axis == "output":
        if conv.groups != 1:
            raise ValueError("Expected dense expansion convolution")
        conv.out_channels = len(keep)
        dim = 0
    else:
        if conv.groups != 1:
            raise ValueError("Expected dense projection convolution")
        conv.in_channels = len(keep)
        dim = 1
    conv.weight = nn.Parameter(conv.weight.detach().index_select(dim, keep).clone())
    if conv.bias is not None and dim == 0:
        conv.bias = nn.Parameter(conv.bias.detach().index_select(0, keep).clone())


def slice_bn(bn, keep):
    bn.num_features = len(keep)
    if bn.affine:
        bn.weight = nn.Parameter(bn.weight.detach()[keep].clone())
        bn.bias = nn.Parameter(bn.bias.detach()[keep].clone())
    if bn.track_running_stats:
        bn.running_mean = bn.running_mean[keep].clone()
        bn.running_var = bn.running_var[keep].clone()


def prune_hidden(model, ratio):
    records = []
    for name, block in model.named_modules():
        if not isinstance(block, UniversalInvertedBottleneckBlock):
            continue
        expand, project = block._expand_conv, block._proj_conv
        channels = expand.conv.out_channels
        # Round retained width up to a multiple of 8; never exceed requested pruning.
        retained = min(channels, max(8, math.ceil(channels * (1 - ratio) / 8) * 8))
        if retained == channels:
            continue
        # Magnitude heuristic on expansion filters folded with their trained BN scale.
        bn = expand.BatchNorm2d
        scale = bn.weight.detach().abs() / (bn.running_var + bn.eps).sqrt()
        score = expand.conv.weight.detach().abs().mean((1, 2, 3)) * scale
        keep = score.topk(retained).indices.sort().values
        slice_conv(expand.conv, keep, "output")
        slice_bn(bn, keep)
        if block.middle_dw_kernel_size:
            slice_conv(block._middle_dw.conv, keep, "depthwise")
            slice_bn(block._middle_dw.BatchNorm2d, keep)
        slice_conv(project.conv, keep, "input")
        records.append({"module": name, "before": channels, "after": retained,
                        "kept_indices": keep.cpu().tolist()})
    if not records:
        raise ValueError("No eligible UIB channels pruned. Check architecture and ratio.")
    return records


def check_forward(model, size):
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, size, size))
    def inspect(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise RuntimeError("Non-finite model output")
        elif isinstance(value, dict):
            for item in value.values():
                inspect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                inspect(item)
    inspect(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "runs/obb/exp_yolo26_mobilenetv4/weights/best.pt"))
    parser.add_argument("--ratio", type=float, default=0.2, help="Fraction of UIB hidden channels (not total parameters)")
    parser.add_argument("--output", default=str(ROOT / "runs/obb/prune_mobilenetv4_20"))
    parser.add_argument("--data", default=str(ROOT / "obb.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate", action="store_true", help="Evaluate original and pruned checkpoints")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--finetune-only", action="store_true", help="Fine-tune --weights without pruning again")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if not 0 < args.ratio < 1:
        parser.error("--ratio must be between 0 and 1")
    if "," in args.device:
        parser.error("Use a single device for this custom trainer")
    torch.set_num_threads(4)
    # Ultralytics prepends runs/task to relative project paths.
    output = Path(args.output).resolve()
    candidate = output / "pruned.pt"
    if not args.finetune_only and candidate.exists():
        raise FileExistsError(f"Choose a fresh --output; refusing to overwrite {candidate}")
    yolo = YOLO(args.weights)
    yolo.model.cpu().float()
    if not args.finetune_only:
        before = sum(p.numel() for p in yolo.model.parameters())
        check_forward(yolo.model, args.imgsz)
        records = prune_hidden(yolo.model, args.ratio)
        after = sum(p.numel() for p in yolo.model.parameters())
        check_forward(yolo.model, args.imgsz)
        output.mkdir(parents=True, exist_ok=True)
        # Source metrics describe the unpruned network, not this new candidate.
        yolo.ckpt = dict(yolo.ckpt or {})
        for key in ("train_metrics", "train_results", "best_fitness"):
            yolo.ckpt.pop(key, None)
        yolo.ckpt.update(epoch=-1, optimizer=None, ema=None, updates=None)
        yolo.save(str(candidate))
        reloaded = YOLO(str(candidate))
        check_forward(reloaded.model.cpu().float(), args.imgsz)
        assert sum(p.numel() for p in reloaded.model.parameters()) == after
        report = {"source": str(Path(args.weights).resolve()), "candidate": str(candidate.resolve()),
                  "requested_hidden_ratio": args.ratio, "parameters_before": before,
                  "parameters_after": after, "parameter_reduction": 1 - after / before,
                  "source_bytes": Path(args.weights).stat().st_size,
                  "candidate_bytes": candidate.stat().st_size,
                  "forward_and_reload_check": "passed", "blocks": records}
        (output / "pruning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "blocks"}, indent=2))
        if args.validate:
            results = {}
            for label, path in (("original", args.weights), ("pruned", candidate)):
                metrics = YOLO(str(path)).val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                                            device=args.device, workers=args.workers,
                                            project=str(output), name=f"val_{label}")
                results[label] = {k: float(v) for k, v in metrics.results_dict.items()}
                (output / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        yolo = reloaded
    if args.finetune or args.finetune_only:
        yolo.train(trainer=PrunedOBBTrainer, data=args.data, epochs=args.epochs,
                   imgsz=args.imgsz, batch=args.batch, device=args.device, workers=args.workers,
                   optimizer="SGD", lr0=0.001, lrf=0.01, warmup_epochs=3,
                   patience=15, close_mosaic=10, mixup=0.0, amp=False,
                   project=str(output), name="finetune", seed=0, resume=False)


if __name__ == "__main__":
    main()
