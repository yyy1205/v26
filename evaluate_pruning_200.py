"""Evaluate the original and un-finetuned structurally pruned 200-epoch models."""
import json
from prune_mobilenetv4_obb import ROOT, YOLO


if __name__ == "__main__":
    output = ROOT / "outputs/pruning_200_comparison"
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, weights in (
        ("original", ROOT / "runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt"),
        ("pruned_only", ROOT / "runs/obb/prune_mobilenetv4_200_20/pruned.pt"),
    ):
        metrics = YOLO(str(weights)).val(
            data=str(ROOT / "obb.yaml"), imgsz=640, batch=16, device=0,
            workers=0, quantize=None, plots=False, project=str(output), name=f"val_{name}",
        )
        records[name] = dict(weights=str(weights), metrics={k: float(v) for k, v in metrics.results_dict.items()},
                             per_class_map50=metrics.box.ap50.tolist(),
                             per_class_map50_95=metrics.box.ap.tolist(),
                             class_indices=metrics.box.ap_class_index.tolist())
        (output / "fresh_validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(json.dumps(records[name], indent=2), flush=True)
