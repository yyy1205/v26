"""Fixed-input inference, raw-window cache and project fusion adapter."""
import copy
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version
from . import fusion
from .roi import ROI
from .core import VERSION, crop, map_detection, detection, digest, file_id, save, read


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()


class Engine:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.out=Path(out)
        self.cap=cv2.VideoCapture(cfg['video'])
        if not self.cap.isOpened(): raise ValueError('Cannot open video')
        self.width=int(self.cap.get(3));self.height=int(self.cap.get(4))
        self.fps=float(self.cap.get(5));self.count=int(self.cap.get(7))
        if min(self.width,self.height,self.count)<=0 or self.fps<=0: raise ValueError('Invalid video metadata')
        self.roi=ROI(cfg['roi'],self.width,self.height) if cfg.get('roi') else None
        identity={'model':file_id(cfg['model']),'video':file_id(cfg['video']),
                  'fusion':cfg['fusion'],'application':cfg.get('application'),
                  'inference':cfg['inference'],'version':VERSION,'ultralytics':ultralytics_version,
                  'torch':torch.__version__,'opencv':cv2.__version__,
                  'implementation':{p.name:file_id(p)['sha256'] for p in Path(__file__).parent.glob('*.py')},
                  'yolo_sources':{str(p):file_id(p)['sha256'] for p in [Path('ultralytics/nn/modules/head.py'),Path('ultralytics/models/yolo/obb/predict.py'),Path('ultralytics/engine/predictor.py')]}}
        identity['roi']={'config':cfg['roi'],'file':file_id(cfg['roi']['path'])} if self.roi else None
        self.identity=identity;self.token=digest(identity)
        self.run_token=digest({'identity':identity,'config':cfg})
        self.out.mkdir(parents=True,exist_ok=True)
        manifest=self.out/'manifest.json'
        if manifest.exists() and read(manifest)['run_token']!=self.run_token:
            raise ValueError('Output config/source mismatch: choose a new output directory (no stale cache reuse).')
        save(manifest,{'run_token':self.run_token,'identity':identity,'config':cfg,
                       'video_size':[self.width,self.height],'fps':self.fps,'frame_count':self.count})
        if self.roi:
            cv2.imwrite(str(self.out/'roi_mask.png'),self.roi.mask)
            first=self.frame(0)
            cv2.imwrite(str(self.out/'roi_preview.jpg'),self.roi.preview(first))
            cv2.imwrite(str(self.out/'roi_detector_input.jpg'),self.roi.apply(first))
        self.model=YOLO(cfg['model'])
        # YOLO26 end-to-end head has an independent top-k cap, not just predict(max_det).
        for module in self.model.model.modules():
            if hasattr(module,'max_det'): module.max_det=cfg['inference']['max_det']
        self.memory={};self.batch_costs=[]
        for key,value in cfg['fusion'].items():
            if key=='CLASS_MEDIAN_LONG':value={int(k):v for k,v in value.items()}
            if key not in ('nms_iou','minimum_side_px'): setattr(fusion,key,value)
        fusion.frame_width=self.width;fusion.frame_height=self.height

    def frame(self,index):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
        ok,frame=self.cap.read()
        if not ok: raise RuntimeError(f'Cannot decode frame {index}')
        return frame

    def predict(self,images):
        c=self.cfg['inference']
        return self.model.predict(images,imgsz=c['input_size'],rect=False,conf=c['confidence'],iou=c['iou'],
                    max_det=c['max_det'],device=c['device'],quantize=16 if c['half'] else 32,verbose=False)

    def warmup(self):
        size=self.cfg['inference']['input_size']
        images=[np.zeros((size,size,3),np.uint8) for _ in range(self.cfg['inference']['batch_size'])]
        for _ in range(self.cfg['benchmark']['warmup_batches']): self.predict(images)
        sync()

    def raw(self,index,frame,windows,cached=True):
        if not cached:
            self.last_detection_mapping_seconds=0.;self.last_crop_seconds=0.;self.last_roi_seconds=0.
        raw=[];missing=[]
        frame_digest=digest({'index':index,'shape':frame.shape,'pixels':__import__('hashlib').sha256(frame.tobytes()).hexdigest()}) if cached else None
        for w in windows:
            key=digest({'identity':self.token,'frame':frame_digest,'window':w})
            path=self.out/'cache'/key[:2]/(key+'.json')
            if cached and key in self.memory: raw.extend(self.memory[key]);continue
            if cached and path.exists():
                data=read(path)
                if data['key']!=key: raise ValueError('Cache integrity mismatch')
                self.memory[key]=data['predictions'];raw.extend(data['predictions']);continue
            missing.append((w,key,path))
        batch=self.cfg['inference']['batch_size']
        if missing and getattr(self,'roi',None) is not None:
            roi_start=time.perf_counter();frame=self.roi.apply(frame)
            if not cached:self.last_roi_seconds=time.perf_counter()-roi_start
        for offset in range(0,len(missing),batch):
            jobs=missing[offset:offset+batch]
            sync();start=time.perf_counter()
            images=[crop(frame,w) for w,_,_ in jobs]
            if not cached:self.last_crop_seconds+=time.perf_counter()-start
            sync();detect_start=time.perf_counter()
            predictions=self.predict(images)
            sync()
            if not cached:self.last_detection_mapping_seconds+=time.perf_counter()-detect_start
            self.batch_costs.append((time.perf_counter()-start)/len(jobs))
            for (w,key,path),result in zip(jobs,predictions):
                mapping_start=time.perf_counter()
                items=[]
                if result.obb is not None:
                    if len(result.obb)>=self.cfg['inference']['max_det']:
                        raise RuntimeError('Per-window max_det reached; increase max_det and use new output directory')
                    for box,cls,conf in zip(result.obb.xywhr.cpu().numpy(),result.obb.cls.cpu().numpy(),result.obb.conf.cpu().numpy()):
                        d=map_detection(box,cls,conf,w)
                        if d is not None:items.append(d)
                if not cached:
                    sync();self.last_detection_mapping_seconds+=time.perf_counter()-mapping_start
                if cached:
                    save(path,{'key':key,'frame_index':index,'window':w,'predictions':items})
                    self.memory[key]=items
                raw.extend(items)
        return raw

    def fuse(self,raw):
        # Original pipeline expects mutable NumPy boxes. Never mutate cached dictionaries.
        dets=copy.deepcopy(raw)
        # Same pre-fusion fragment gate as tracktworoi.sliced_predict_obb_direct:
        # native original-pixel short side <20 is discarded before stitching/NMM.
        # Raw cache remains unfiltered so it is not confused with fused reference.
        dets=[d for d in dets if min(d['xywhr'][2:4])>=self.cfg['fusion']['minimum_side_px']]
        if getattr(self,'roi',None) is not None:dets=[d for d in dets if self.roi.contains(d)]
        for d in dets:d['xywhr']=np.asarray(d['xywhr'],np.float32)
        result=fusion._full_detection_pipeline(dets,nms_iou_thr=self.cfg['fusion']['nms_iou'])
        if getattr(self,'roi',None) is not None:result=[d for d in result if self.roi.contains(d)]
        limit=self.cfg['inference']['max_frame_detections']
        if limit and len(result)>=limit: raise RuntimeError('Full-frame detection guard reached; no truncation applied')
        return [detection(d['xywhr'],d['cls'],d['conf'],d.get('sources',[])) for d in result]

    def detect(self,index,frame,windows,cached=True):
        return self.fuse(self.raw(index,frame,windows,cached))

    def timed(self,index,frame,windows):
        self.last_detection_mapping_seconds=0.
        sync();start=time.perf_counter()
        result=self.detect(index,frame,windows,cached=False)
        sync()
        return result,time.perf_counter()-start
