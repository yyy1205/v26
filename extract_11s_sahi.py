"""Extract the first frame at/after 11 seconds and run SAHI OBB detection."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import math
import json
import time
import argparse
from collections import Counter
import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',default=r'F:\华南城10.11\DJI_20251011162341_0217_D.MP4')
    parser.add_argument('--seconds',type=float,default=11)
    args=parser.parse_args()
    video=Path(args.video)
    weights=ROOT/'runs/obb/exp_yolo26_mobilenetv4/weights/best.pt'
    seconds=args.seconds
    assert math.isfinite(seconds) and seconds>=0
    time_label=f'{seconds:g}s'
    out=ROOT/'outputs'/f'{video.stem}_{time_label}_sahi'
    out.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(video))
    assert cap.isOpened(),str(video)
    fps=cap.get(cv2.CAP_PROP_FPS)
    assert math.isfinite(fps) and fps>0
    index=math.ceil(seconds*fps-1e-8)
    assert index<cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,frame=cap.read();assert ok
    reported_ms=cap.get(cv2.CAP_PROP_POS_MSEC)
    cap.release()
    image_path=out/f'frame_{time_label}.png'
    assert cv2.imwrite(str(image_path),frame)
    detector=AutoDetectionModel.from_pretrained(model_type='ultralytics',model_path=str(weights),
                confidence_threshold=.3,device='cuda:0',image_size=960)
    started=time.perf_counter()
    result=get_sliced_prediction(str(image_path),detector,slice_height=960,slice_width=960,
             overlap_height_ratio=.3,overlap_width_ratio=.3,perform_standard_pred=True,
             postprocess_type='NMS',postprocess_match_metric='IOS',postprocess_match_threshold=.5,
             postprocess_class_agnostic=False,verbose=1)
    elapsed=time.perf_counter()-started
    rows=[];vis=frame.copy()
    colors=[(30,220,30),(30,150,255),(230,130,30)]
    for number,obj in enumerate(result.object_prediction_list,1):
        if obj.mask is None or not obj.mask.segmentation:
            raise RuntimeError('OBB polygon missing; refusing to silently output axis-aligned boxes')
        # SAHI stores shifted OBB polygons as segmentation. Mask clipping may
        # produce >4 vertices, so reconstruct the enclosing rotated rectangle.
        points=np.concatenate([np.asarray(s,np.float32).reshape(-1,2) for s in obj.mask.segmentation])
        if len(points)!=4:points=cv2.boxPoints(cv2.minAreaRect(points))
        assert np.isfinite(points).all()
        cid=int(obj.category.id);score=float(obj.score.value)
        rows.append({'id':number,'class_id':cid,'class_name':obj.category.name,
                     'confidence':score,'points':points.tolist()})
        color=colors[cid%len(colors)];poly=np.rint(points).astype(np.int32)
        cv2.polylines(vis,[poly],True,color,2,cv2.LINE_AA)
        x,y=poly.min(axis=0);pos=(int(max(0,x)),int(max(15,y-4)))
        label=f'{number} {obj.category.name} {score:.2f}'
        cv2.putText(vis,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(vis,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    with (out/'detections.txt').open('w',encoding='utf-8') as f:
        f.write('# detection_id class_id confidence x1 y1 x2 y2 x3 y3 x4 y4 class_name; coordinates=pixels\n')
        for row in rows:
            coords=' '.join(f'{v:.3f}' for pair in row['points'] for v in pair)
            f.write(f"{row['id']} {row['class_id']} {row['confidence']:.6f} {coords} {row['class_name']}\n")
    assert cv2.imwrite(str(out/'detections_visualized.png'),vis)
    meta={'video':str(video),'weights':str(weights),'requested_seconds':seconds,'fps':fps,
          'frame_index_zero_based':index,'nominal_frame_seconds':index/fps,'opencv_reported_ms':reported_ms,
          'resolution':[frame.shape[1],frame.shape[0]],'slice_size':960,'overlap':.3,
          'confidence':.3,'postprocess':'SAHI class-aware NMS IOS=0.5',
          'perform_standard_pred':True,'count':len(rows),'counts_by_class':dict(Counter(r['class_name'] for r in rows)),
          'inference_wall_seconds':elapsed,'sahi_durations':result.durations_in_seconds}
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
