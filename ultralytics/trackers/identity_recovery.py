"""Optional post-association recovery. Normal BoT-SORT assignments remain unchanged.

Dormant identities never enter normal IoU assignment. Appearance is computed only
when a leftover detection has geometrically plausible lost/dormant candidates.
Only the intersection of the road ROI and image-edge band is a candidate portal.
"""
from dataclasses import dataclass, asdict
from collections import deque
import cv2
import numpy as np
from .bot_sort import BOTSORT
from .basetrack import TrackState
from .utils import matching


@dataclass
class RecoveryPolicy:
    startup_frames: int = 10
    boundary_px: float = 60.  # Exit band; legacy name retained for saved policies.
    entry_boundary_px: float = 80.  # Entry-only band in native-image pixels.
    portal_mode: str = 'roi_image_edge'
    exit_projection_frames: int = 10
    min_gap: int = 2
    max_speed: float = 20.
    max_search_radius: float = 600.
    min_size_iou: float = .5
    min_similarity: float = .65
    min_margin: float = .03
    geometry_weight: float = .05
    min_recovery_iou: float = .10  # Rotated ProbIoU, matching the normal OBB metric.
    gallery_interval: int = 5
    gallery_size: int = 3
    retain_dormant: bool = True
    entry_memory: bool = True
    entry_memory_max_gap: int = 10
    entry_memory_max_age: int = 60
    entry_memory_max_radius: float = 100.
    custom_exit_regions: tuple = ()  # Optional scene-specific polylines; exit-only.
    custom_entry_regions: tuple = ()  # Explicit user-designated portals only.


def vehicle_crop(frame, box, pad=1.18):
    x,y,w,h,a=map(float,box)
    if h>w:w,h,a=h,w,a+np.pi/2
    radius=int(np.hypot(w,h)*pad/2)+4
    x1,y1=max(0,int(x)-radius),max(0,int(y)-radius)
    patch=frame[y1:min(frame.shape[0],int(y)+radius+1),x1:min(frame.shape[1],int(x)+radius+1)]
    if patch.size==0 or min(w,h)<2:return None
    center=(x-x1,y-y1)
    matrix=cv2.getRotationMatrix2D(center,np.degrees(a),1.)
    rotated=cv2.warpAffine(patch,matrix,(patch.shape[1],patch.shape[0]),borderMode=cv2.BORDER_REPLICATE)
    crop=cv2.getRectSubPix(rotated,(max(2,round(w*pad)),max(2,round(h*pad))),center)
    return cv2.resize(crop,(128,256))


class VRAIEncoder:
    def __init__(self,path):
        import sys
        sys.path.insert(0,r'D:\deep-person-reid-master')
        import torch
        import torchreid
        self.extractor=torchreid.utils.FeatureExtractor(model_name='osnet_ain_x1_0',
            model_path=str(path),device='cuda' if torch.cuda.is_available() else 'cpu',image_size=(256,128))

    def __call__(self,crops):
        # FeatureExtractor treats ndarray input as RGB; saved crops are OpenCV BGR.
        feats=self.extractor([cv2.cvtColor(c,cv2.COLOR_BGR2RGB) for c in crops]).cpu().numpy()
        return feats/np.maximum(np.linalg.norm(feats,axis=1,keepdims=True),1e-12)


class RecoveryBOTSORT(BOTSORT):
    def __init__(self,args,roi_mask,recovery_encoder,policy=None,enabled=True):
        if args.with_reid:raise ValueError('Normal association ReID must remain disabled')
        if args.obb_state_model!='xywh':raise ValueError('Initial recovery implementation is validated for 8D only')
        super().__init__(args)
        self.policy=policy or RecoveryPolicy()
        if not 0 <= self.policy.min_recovery_iou <= 1:
            raise ValueError('min_recovery_iou must be in [0, 1]')
        if self.policy.portal_mode != 'roi_image_edge':
            raise ValueError('Only ROI intersected with the image-edge band is supported')
        self.enabled=enabled
        self.roi_mask=roi_mask.astype(np.uint8)
        self.recovery_encoder=recovery_encoder
        self.dormant={}
        self.galleries={}
        self.events=[]
        self.current_image=None
        self.entry_seeds={}
        self.entry_matches={}
        self._next_entry_seed=0
        self.confirmed_custom_exits={}

    def inside(self,point):
        x,y=map(float,point);h,w=self.roi_mask.shape
        return 0<=x<w and 0<=y<h and bool(self.roi_mask[int(y),int(x)])

    def boundary_distance_at(self,point):
        """Distance to image edge in native pixels; ROI membership is checked separately."""
        x,y=map(float,point);h,w=self.roi_mask.shape
        return max(0.,min(x,y,w-1-x,h-1-y))

    def in_portal(self,point):
        return self.inside(point) and self.boundary_distance_at(point)<=self.policy.boundary_px

    def in_entry_portal(self,point):
        if not self.inside(point):return False
        if self.boundary_distance_at(point)<=self.policy.entry_boundary_px:return True
        p=np.asarray(point,dtype=float)
        for region in self.policy.custom_entry_regions:
            points=np.asarray(region['points'],dtype=float)
            for a,b in zip(points[:-1],points[1:]):
                delta=b-a;den=float(delta@delta)
                if den<=0:continue
                nearest=a+np.clip(float((p-a)@delta)/den,0,1)*delta
                if np.linalg.norm(p-nearest)<=self.policy.entry_boundary_px:return True
        return False

    def exiting(self,track):
        if track.track_id in self.confirmed_custom_exits:return True
        if self._custom_exit_region(track) is not None:return True
        mean=track.last_observed_mean
        if mean is None:return False
        p=mean[:2];v=mean[4:6]
        projected=p+self.policy.exit_projection_frames*v
        h,w=self.roi_mask.shape
        return (self.in_portal(p)
                and np.linalg.norm(v)>.5
                and not (0<=projected[0]<w and 0<=projected[1]<h))

    def _custom_exit_region(self,track):
        """Exit requires outward ROI motion near a designated region, not proximity alone."""
        mean=track.last_observed_mean
        if mean is None or not self.policy.custom_exit_regions:return None
        p=mean[:2];v=mean[4:6];projected=p+self.policy.exit_projection_frames*v
        if np.linalg.norm(v)<=.5 or not self.inside(p) or self.inside(projected):return None
        for region in self.policy.custom_exit_regions:
            points=np.asarray(region['points'],dtype=float)
            for a,b in zip(points[:-1],points[1:]):
                delta=b-a;den=float(delta@delta)
                if den<=0:continue
                nearest=a+np.clip(float((p-a)@delta)/den,0,1)*delta
                if np.linalg.norm(p-nearest)<=self.policy.boundary_px:return region['id']
        return None

    def update(self,results,img=None,**kwargs):
        self.current_image=img
        if self.enabled:self._update_entry_memory(results)
        output=super().update(results,img=img,**kwargs)
        if self.enabled:
            for t in self.lost_stracks:
                if t.track_id in self.confirmed_custom_exits:continue
                region=self._custom_exit_region(t)
                if region is not None:
                    self.confirmed_custom_exits[t.track_id]=region
                    self.events.append(dict(type='custom_exit_confirmed',frame=self.frame_id-1,
                        id=t.track_id,region=region,last_observed_frame=t.last_observed_frame-1))
        # Keep permission through tentative-track failure, but consume it once
        # normal matching or recovery has produced a confirmed identity.
        for t in self.tracked_stracks:
            if t.is_activated and t.frame_id==self.frame_id:
                seed=self.entry_matches.get(int(t.idx))
                if seed is not None:self.entry_seeds.pop(seed,None)
        if self.enabled and img is not None:
            for t in self.tracked_stracks:
                if not t.is_activated or t.frame_id!=self.frame_id:continue
                gallery=self.galleries.setdefault(t.track_id,deque(maxlen=self.policy.gallery_size))
                if gallery and self.frame_id-gallery[-1]['frame']<self.policy.gallery_interval:continue
                crop=vehicle_crop(img,t.xywha)
                if crop is not None:gallery.append(dict(frame=self.frame_id,crop=crop,feature=None))
        self.current_image=None
        return output

    def _update_entry_memory(self,results):
        """Associate entrance evidence only; never assign or change a track ID."""
        self.entry_matches={}
        if not self.policy.entry_memory:
            self.entry_seeds.clear()
            return
        frame=self.frame_id+1
        self.entry_seeds={k:s for k,s in self.entry_seeds.items()
            if frame-s['last']<=self.policy.entry_memory_max_gap
            and frame-s['born']<=self.policy.entry_memory_max_age}
        detections=self.init_track(results,None)
        valid=[i for i,d in enumerate(detections)
               if d.score>self.args.track_low_thresh and self.inside(d.xywh[:2])]
        edges=[]
        for key,seed in self.entry_seeds.items():
            gap=frame-seed['last']
            for i in valid:
                d=detections[i];box=d.xywh
                if d.cls!=seed['cls']:continue
                if self._size_iou(*seed['box'][2:4],*box[2:4])<self.policy.min_size_iou:continue
                if np.linalg.norm(box[:2]-seed['box'][:2])>min(self.policy.entry_memory_max_radius,gap*self.policy.max_speed):continue
                edges.append((key,i))
        # Reject ambiguous geometry rather than transfer entry permission to a neighbour.
        for key,i in edges:
            if sum(k==key for k,_ in edges)!=1 or sum(j==i for _,j in edges)!=1:continue
            self.entry_matches[i]=key
            self.entry_seeds[key].update(box=detections[i].xywh.copy(),last=frame)
        for i in valid:
            if i in self.entry_matches or not self.in_entry_portal(detections[i].xywh[:2]):continue
            # Ambiguous observations must not create duplicate permission records.
            if any(j==i for _,j in edges):continue
            key=self._next_entry_seed;self._next_entry_seed+=1
            self.entry_seeds[key]=dict(box=detections[i].xywh.copy(),cls=detections[i].cls,born=frame,last=frame)
            self.entry_matches[i]=key
            self.events.append(dict(type='entry_remembered',frame=frame-1,det_index=i,seed=key))

    def _entry_birth_allowed(self,det):
        return (self.frame_id<=self.policy.startup_frames or self.in_entry_portal(det.xywh[:2])
                or (self.policy.entry_memory and self.entry_matches.get(int(det.idx)) in self.entry_seeds))

    def _gallery_feature(self,tid):
        gallery=self.galleries.get(tid,[])
        missing=[item for item in gallery if item['feature'] is None]
        if missing:
            for item,feat in zip(missing,self.recovery_encoder([i['crop'] for i in missing])):item['feature']=feat
        if not gallery:return None
        feat=np.mean([i['feature'] for i in gallery],axis=0)
        return feat/max(np.linalg.norm(feat),1e-12)

    def _init_new_tracks(self,u_detection,detections,activated,refind=None):
        if not self.enabled:return super()._init_new_tracks(u_detection,detections,activated,refind)
        refind=refind if refind is not None else activated
        remaining=[i for i in u_detection if detections[i].score>=self.args.new_track_thresh]
        pool={t.track_id:t for t in [*self.lost_stracks,*self.tracked_stracks]
              if t.state==TrackState.Lost and t.is_activated}
        pool.update(self.dormant)
        candidates=[t for t in pool.values() if t.last_observed_frame is not None
                    and self.frame_id-t.last_observed_frame>=self.policy.min_gap
                    and not self.exiting(t) and self.galleries.get(t.track_id)]
        proposals=[]
        for j in remaining:
            det=detections[j]
            # Entries follow existing new-track behavior; internal births trigger recovery.
            if self._entry_birth_allowed(det):continue
            eligible=[];overlaps={}
            for t in candidates:
                gap=self.frame_id-t.last_observed_frame
                dist=np.linalg.norm(det.xywh[:2]-t.last_observed_mean[:2])
                if dist>min(self.policy.max_search_radius,gap*self.policy.max_speed):continue
                if t.cls!=det.cls or self._size_iou(*t.last_observed_mean[2:4],*det.xywh[2:4])<self.policy.min_size_iou:continue
                # Lost tracks use their current Kalman prediction. Dormant tracks
                # have no valid current prediction, so require overlap with their
                # last observed box instead of permitting appearance-only jumps.
                reference=(np.r_[t.last_observed_mean[:4],t.angle] if t.track_id in self.dormant else t.xywha)
                iou=float(1-matching.iou_distance([reference],[det.xywha])[0,0])
                if iou < self.policy.min_recovery_iou:
                    self.events.append(dict(type='recovery_iou_rejected',frame=self.frame_id-1,
                        id=t.track_id,det_index=int(det.idx),iou=iou,
                        threshold=self.policy.min_recovery_iou,from_dormant=t.track_id in self.dormant))
                    continue
                overlaps[t.track_id]=iou
                eligible.append(t)
            if not eligible:continue
            crop=vehicle_crop(self.current_image,det.xywha)
            if crop is None:continue
            feature=self.recovery_encoder([crop])[0]
            scored=[]
            for t in eligible:
                sim=float(feature@self._gallery_feature(t.track_id))
                iou=overlaps[t.track_id]
                score=sim+self.policy.geometry_weight*iou
                scored.append((score,sim,iou,t))
            scored.sort(key=lambda x:-x[0])
            best=scored[0];margin=best[0]-scored[1][0] if len(scored)>1 else None
            self.events.append(dict(type='candidate',frame=self.frame_id-1,det_index=int(det.idx),
                options=[dict(id=t.track_id,score=s,similarity=sim,iou=iou) for s,sim,iou,t in scored]))
            if best[1]>=self.policy.min_similarity and (margin is None or margin>=self.policy.min_margin):
                proposals.append((best[0],j,best[3],best[1],margin,best[2]))
        # Mutual ambiguity protection: one old identity must not fit two leftover detections equally well.
        accepted=[]
        for score,j,t,sim,margin,iou in sorted(proposals,key=lambda p:-p[0]):
            rivals=[p[0] for p in proposals if p[2].track_id==t.track_id and p[1]!=j]
            if rivals and score-max(rivals)<self.policy.min_margin:continue
            if any(old.track_id==t.track_id for _,old in accepted):continue
            det=detections[j];was_dormant=t.track_id in self.dormant
            # Reset stale dynamics at the current observation, retaining the original identity.
            t.mean,t.covariance=self.kalman_filter.initiate(t.convert_coords(det.tlwh))
            t.re_activate(det,self.frame_id,new_id=False)
            self.dormant.pop(t.track_id,None)
            self.removed_stracks=[old for old in self.removed_stracks if old.track_id!=t.track_id]
            refind.append(t);accepted.append((j,t))
            self.events.append(dict(type='recovered',frame=self.frame_id-1,id=t.track_id,
                det_index=int(det.idx),similarity=sim,margin=margin,from_dormant=was_dormant,
                iou=iou))
        recovered={j for j,_ in accepted};births=[]
        for j in remaining:
            if j in recovered:continue
            det=detections[j]
            if self._entry_birth_allowed(det):
                births.append(j)
                if not self.in_entry_portal(det.xywh[:2]) and int(det.idx) in self.entry_matches:
                    self.events.append(dict(type='entry_memory_birth',frame=self.frame_id-1,
                        det_index=int(det.idx),seed=self.entry_matches[int(det.idx)]))
            else:
                # Unresolved internal detections stay unassigned; do not invent/reuse an ID.
                self.events.append(dict(type='internal_deferred',frame=self.frame_id-1,det_index=int(det.idx)))
        super()._init_new_tracks(births,detections,activated,refind)

    def _remove_stale_lost(self,removed):
        if not self.enabled:return super()._remove_stale_lost(removed)
        stale=[t for t in self.lost_stracks if t.state==TrackState.Lost and self.frame_id-t.end_frame>self.max_frames_lost]
        for t in stale:
            if self.policy.retain_dormant and not self.exiting(t) and t.is_activated:
                self.dormant[t.track_id]=t
                self.events.append(dict(type='archived',frame=self.frame_id-1,id=t.track_id))
            else:
                t.mark_removed();removed.append(t)
                self.galleries.pop(t.track_id,None)
                self.events.append(dict(type='exit_removed' if self.exiting(t) else 'expired_removed',frame=self.frame_id-1,id=t.track_id))
        stale_ids={t.track_id for t in stale}
        self.lost_stracks=[t for t in self.lost_stracks if t.track_id not in stale_ids]
