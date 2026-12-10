"""Compare saved detector output with GT77 on the original video; no inference rerun."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/scene2_0193_segment1_roi_v2_iou010'
OUT = RUN / 'gt77_detection_review'
OUT.mkdir(exist_ok=True)
p = json.loads((RUN / 'protocol.json').read_text())
details = {r['frame']: r for r in json.loads((RUN / 'fn_transfer_review/fn_frame_details.json').read_text())['77']}
GREEN, ORANGE = (80, 240, 80), (0, 165, 255)

def text(im, s, xy, color=(240, 240, 240), scale=.55):
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def panel(raw, row, detections):
    b = row['gt_box']
    # Fixed crop size, same scale in every frame, centered on annotated GT77.
    x = max(0, min(raw.shape[1]-320, round(b[0])-160))
    y = max(0, min(raw.shape[0]-240, round(b[1])-120))
    crop = raw[y:y+240, x:x+320].copy()
    ann = crop.copy()
    def draw(box, color, label, above=True):
        pts = cv2.boxPoints(((float(box[0]-x), float(box[1]-y)),
                            (float(box[2]), float(box[3])), float(np.degrees(box[4]))))
        cv2.polylines(ann, [np.rint(pts).astype(np.int32)], True, color, 1, cv2.LINE_AA)
        pos = (max(0, int(pts[:,0].min())), min(233, max(12, int(pts[:,1].min())-4 if above else int(pts[:,1].max())+12)))
        text(ann, label, pos, color, .36)
    for d in detections:
        if x-80 < d['xywhr'][0] < x+400 and y-80 < d['xywhr'][1] < y+320:
            draw(d['xywhr'], ORANGE, f"{d['conf']:.3f}")
    draw(b, GREEN, 'GT77', False)
    out = np.zeros((570, 1280, 3), np.uint8)
    out[40:520,:640] = cv2.resize(crop, (640,480))
    out[40:520,640:] = cv2.resize(ann, (640,480))
    text(out, 'Original video - GT77 centered', (12,26))
    text(out, 'Green: GT77 | Orange: actual detector boxes + confidence', (652,26), scale=.48)
    status = 'No matching detection (polygon IoU >= 0.5)' if row['conf'] is None else f"Matched detection confidence: {row['conf']:.3f}"
    text(out, f"Frame {row['frame']} | {row['frame']/25:.2f}s | {status}", (12,550), scale=.65)
    return out

chosen = {0, 9, 300, 600, 615, 634, 800, 900, 963}
saved = {}
cap = cv2.VideoCapture(p['video'])
assert cap.isOpened()
video = OUT / 'GT77_actual_detections_0-39.32s.mp4'
writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25, (1280,570))
assert writer.isOpened()
with (RUN/'F_full_recovery.jsonl').open() as fh:
    for line in fh:
        record = json.loads(line)
        f = record['frame']
        if f > max(details): break
        ok, raw = cap.read()
        assert ok, f
        row = details[f]
        frame = panel(raw, row, record['detections'])
        writer.write(frame)
        if f in chosen:
            cv2.imwrite(str(OUT/f'frame_{f:04d}.jpg'), frame)
            saved[f] = cv2.resize(frame, (960,428))
        if f % 250 == 0: print('rendered', f, flush=True)
writer.release()
cap.release()
cells = [saved[f] for f in sorted(chosen)]
sheet = np.vstack([np.hstack(cells[i:i+3]) for i in range(0,9,3)])
assert cv2.imwrite(str(OUT/'GT77_keyframes.jpg'), sheet)
check = cv2.VideoCapture(str(video))
assert int(check.get(cv2.CAP_PROP_FRAME_COUNT)) == len(details)
check.release()
print(str(OUT), flush=True)
