"""Write a transparent report after the complete fixed-input ablation finishes."""
import json
import argparse
from pathlib import Path

OUT=Path(__file__).resolve().parent/'outputs/fragment_ablation_0037_30s'


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.out
    data=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    labels={'A_nms':'A: ProbIoU-NMS baseline','B_ios_conf':'B: IoS grouping, confidence representative',
            'C_ios_area':'C: IoS grouping, largest-area representative','D_truncation':'D: C + truncation scoring/rejection',
            'E_stitch':'E: D + fragment stitching','F_full':'F: E + cross-class deduplication'}
    lines=['# 0037: first 30 seconds, fragment-aware postprocessing ablation','',
           f"Evaluated {data['frames']} consecutive source frames at {p['fps']:.6f} fps. Video and CVAT frame indices both start at zero. No temporal subsampling.",'',
           '## Protocol','',
           f"Video: `{p['video']}`. Model: `{p['model']}`.",
           f"GT: `{p['gt']}`.",
           (f"Crops {p['slice_sizes']}, model input {p['input_sizes']}, overlap {p['overlap']:.0%}, batch {p['batch']}, FP32, confidence {p['conf']}. ROI mode {p['roi_mode']}; centers outside ROI and boxes with minimum side <20 px are filtered identically in all arms."
            if 'slice_sizes' in p else 'Native 960 and 1280 crops, 30% overlap, inference batch 4, FP32, confidence 0.3. ROI blurred outside the mask; centers outside ROI and boxes with minimum side <20 px are filtered identically in all arms.'),
           'Identical raw detection caches are used by all variants. All trackers use the existing 8D xywh BOTSORT settings, sparse optical flow GMC and no ReID. No 12D change is mixed into this experiment.',
           'GT includes explicit visible CVAT boxes whose centers are inside the ROI, including partially visible frame-edge vehicles. There is no stable-size/fully-entered filtering. Consequently these MOT values must not be compared directly with earlier evaluations using different filters.',
           'Detection matching uses exact rotated-polygon IoU >=0.5, same class, maximum-cardinality one-to-one assignment followed by IoU preference. MOT uses class-agnostic exact polygon IoU >=0.5 and motmetrics association.',
           '## Detection at fixed confidence 0.3','',
           '| Variant | P % | R % | TP | FP | FN | Boundary R % | Duplicate FP/frame | Matched IoU |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,r in data['results'].items():
        lines.append(f"| {labels[key]} | {100*r['precision']:.3f} | {100*r['recall']:.3f} | {int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {100*r['boundary_recall']:.3f} | {r['duplicates_per_frame']:.4f} | {r['mean_matched_iou']:.4f} |")
    lines+=['','Boundary GT is defined by GT geometry crossing an internal boundary segment of an active slice. Duplicate FP means an unmatched prediction with class-correct IoU >=0.5 to at least one GT. These are operational metrics, not full-confidence-range mAP.','',
            '## Fixed-tracker effects','',
            '| Variant | MOTA % | IDF1 % | ID switches | Fragmentations | MOT FP | MOT FN |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for key,r in data['results'].items():
        m=r['mot'];lines.append(f"| {key} | {100*m['mota']:.3f} | {100*m['idf1']:.3f} | {int(m['num_switches'])} | {int(m['num_fragmentations'])} | {int(m['num_false_positives'])} | {int(m['num_misses'])} |")
    lines+=['','## Module activity and timing','',
            '| Variant | Rejected fragments | Stitched pairs | Multi-GT overlap candidates | Postprocess ms/frame | Tracker ms/frame |',
            '|---|---:|---:|---:|---:|---:|']
    for key,r in data['results'].items():
        lines.append(f"| {key} | {int(r['rejected'])} | {int(r['stitched_pairs'])} | {int(r['multi_gt_overlap_predictions'])} | {r['post_ms_per_frame']:.2f} | {1000*r['track_seconds']/data['frames']:.2f} |")
    lines+=['','## Interpretation limits','',
            '- This is one 30-second development segment, not an independent multi-scene benchmark. Thresholds were frozen; no tuning was performed in this run.',
            '- Successive variants estimate incremental effects conditional on earlier components, not independent causal contributions.',
            '- Multi-GT overlap candidates are only a geometric warning (prediction IoU >=0.3 with multiple same-class GTs), not verified wrong merges. Manual review and source-level attribution are needed before reporting a false-merge rate.',
            '- mAP and HOTA were not computed in this run. Do not label fixed-threshold P/R as mAP.',
            '- The runner loads postprocessing declarations from tracktworoi.py without launching its UI/video loop. It adds mathematically exact AABB rejection before polygon intersection; two smoke-frame outputs were checked for exact detection equivalence. Main production code is unchanged. Reported postprocessing speed applies to the runner implementation.',
            '- Model inference and raw cache time are shared across six arms; per-arm postprocess/track timings exclude GT evaluation. These are not six production end-to-end FPS measurements.',
            '- Evaluation decodes original video frames with timestamps below 30 seconds to avoid re-encoding or cut alignment effects.',
            '- Green boxes in overlay images are GT, red boxes are predictions.','',
            'Artifacts: protocol.json, source_identity.json, summary.json, cache/*.json, A_nms.jsonl through F_full.jsonl.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':main()
