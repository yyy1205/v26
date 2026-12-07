"""Static polygons compatible with tracktworoi.py; original image coordinates."""
import cv2
import numpy as np
from .core import read


class ROI:
    def __init__(self,cfg,width,height):
        self.cfg=cfg;data=read(cfg['path'])
        self.polygons=data['roi_polys_modes'] if isinstance(data,dict) else data
        self.mask=np.zeros((height,width),np.uint8)
        for mode,value in [(1,255),(2,0)]:
            for p in self.polygons:
                points=np.asarray(p['pts'],np.float64)
                if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():raise ValueError('Invalid ROI polygon')
                if np.any(points<0) or np.any(points[:,0]>width) or np.any(points[:,1]>height):raise ValueError('ROI coordinates exceed video dimensions; do not auto-rescale')
                if p['mode'] not in (1,2):raise ValueError('Invalid ROI mode')
                if p['mode']==mode:cv2.fillPoly(self.mask,[points.astype(np.int32)],value)
        if not self.mask.any():raise ValueError('Empty ROI')
        if cfg['mode'] not in ('blur','black','filter_only'):raise ValueError('Invalid ROI preprocessing mode')
        self.alpha=cv2.GaussianBlur(self.mask.astype(np.float32)/255.,(self.kernel(cfg['feather']),)*2,0)[...,None]

    def kernel(self,value):
        value=max(1,int(value));value+=1-value%2
        limit=min(self.mask.shape);limit=limit if limit%2 else limit-1
        return min(value,limit)

    def apply(self,frame):
        if self.cfg['mode']=='filter_only':return frame
        if self.cfg['mode']=='black':return cv2.bitwise_and(frame,frame,mask=self.mask)
        blurred=cv2.GaussianBlur(frame,(self.kernel(self.cfg['blur_kernel']),)*2,0)
        return (frame.astype(np.float32)*self.alpha+blurred.astype(np.float32)*(1-self.alpha)).astype(np.uint8)

    def contains(self,d):
        x,y=d['xywhr'][:2];h,w=self.mask.shape
        return 0<=x<w and 0<=y<h and bool(self.mask[int(y),int(x)])

    def preview(self,frame):
        image=frame.copy()
        for p in self.polygons:cv2.polylines(image,[np.array(p['pts'],np.int32)],True,(0,255,255) if p['mode']==1 else (0,0,255),3)
        return image
