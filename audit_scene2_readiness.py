"""Read-only scene2 input audit; artifacts are stored in the workspace."""
import json,math,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from mixed_slice.roi import ROI
from mixed_slice.core import grid
from run_fragment_ablation_30s import poly,save

out=Path('outputs/scene2_0193_readiness');out.mkdir(exist_ok=True)
video=Path(r'E:\DJI\9\DJI_20240310135754_0193_D.MP4');gtpath=video.parent/'mota02.xml';roipath=video.with_name(video.stem+'_roi.json')
cap=cv2.VideoCapture(str(video));assert cap.isOpened()
w,h,count=map(int,[cap.get(3),cap.get(4),cap.get(7)]);fps=cap.get(5)
cfg=json.loads(Path('scene_slices_config.json').read_text(encoding='utf-8'))
cfg.update(video=str(video),model=str(Path('runs/obb/prune_slimneck_200_20/finetune/weights/best.pt').resolve()),output=str(out/'experiment'))
cfg['roi']['path']=str(roipath);save(out/'scene2_config.json',cfg)
roi=ROI(cfg['roi'],w,h);windows=[x for x in grid(w,h,1600,.2) if roi.mask[x['y']:x['y']+x['valid_h'],x['x']:x['x']+x['valid_w']].any()]
save(out/'roi_snapshot.json',json.loads(roipath.read_text(encoding='utf-8')))
root=ET.parse(gtpath).getroot();size=[int(root.findtext('.//original_size/'+k)) for k in ['width','height']]
samples=[0,math.ceil(30*fps),math.ceil(60*fps),math.ceil(90*fps),math.ceil(120*fps)-1]
sampleboxes={f:[] for f in samples};visible=np.zeros(count,dtype=int);inside=np.zeros(count,dtype=int)
labels=Counter();nodes=Counter();bad=[];duplicates=[];short=[];clipped=0;track_ids=[]
for track in root.findall('track'):
    tid=int(track.get('id'));track_ids.append(tid);labels[track.get('label')]+=1;seen=set()
    for n in track:
        nodes[n.tag]+=1
        if n.tag!='box':continue
        f=int(n.get('frame'))
        if f in seen:duplicates.append([tid,f])
        seen.add(f)
        if n.get('outside')=='1':continue
        x,y,x2,y2=[float(n.get(k)) for k in ['xtl','ytl','xbr','ybr']]
        if not np.isfinite([x,y,x2,y2]).all() or x2<=x or y2<=y or not 0<=f<count:bad.append([tid,f]);continue
        b=[(x+x2)/2,(y+y2)/2,x2-x,y2-y,np.deg2rad(float(n.get('rotation',0)))];visible[f]+=1
        if x<0 or y<0 or x2>w or y2>h:clipped+=1
        if roi.contains({'xywhr':b}):
            inside[f]+=1
            if f<math.ceil(120*fps):short.append(min(x2-x,y2-y))
        if f in sampleboxes:sampleboxes[f].append(dict(id=tid,label=track.get('label'),box=b))
for f,boxes in sampleboxes.items():
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    img=roi.preview(img)
    for item in boxes:
        b=item['box'];color=(0,255,0) if roi.contains({'xywhr':b}) else (150,150,150)
        cv2.polylines(img,[np.int32(poly(b))],True,color,2)
        cv2.putText(img,str(item['id']),(int(b[0]),int(b[1])-20),0,.6,color,2)
    cv2.putText(img,f'Frame {f} / {f/fps:.2f}s | GREEN GT inside ROI; YELLOW/RED ROI',(20,50),0,1,(0,255,255),2)
    cv2.imwrite(str(out/f'gt_roi_frame{f:06d}.jpg'),img)
cv2.imwrite(str(out/'roi_mask.png'),roi.mask)
border={}
for k,line in [('left',roi.mask[:,0]),('right',roi.mask[:,-1]),('top',roi.mask[0]),('bottom',roi.mask[-1])]:
    v=np.flatnonzero(line);ranges=[]
    for x in v:
        if ranges and x==ranges[-1][-1]+1:ranges[-1][-1]=int(x)
        else:ranges.append([int(x),int(x)])
    border[k]=ranges
segments=[]
for i in range(4):
    a,b=math.ceil(i*30*fps),math.ceil((i+1)*30*fps)
    segments.append(dict(seconds=[i*30,(i+1)*30],frame_range=[a,b-1],frames=b-a,
        gt_observations=int(inside[a:b].sum()),min_gt_per_frame=int(inside[a:b].min()),max_gt_per_frame=int(inside[a:b].max()),
        empty_gt_frames=np.flatnonzero(inside[a:b]==0).tolist()))
res=dict(video=str(video),width=w,height=h,fps=fps,frame_count=count,duration=count/fps,gt=str(gtpath),gt_size=size,
    metadata_size_matches=size==[w,h],labels=dict(labels),annotation_nodes=dict(nodes),tracks=len(track_ids),unique_track_ids=len(set(track_ids)),
    duplicate_track_frames=duplicates,invalid_boxes=bad,visible_frame_range=[int(np.flatnonzero(visible)[0]),int(np.flatnonzero(visible)[-1])],
    partially_outside_boxes=clipped,roi=str(roipath),roi_sha256=hashlib.sha256(roipath.read_bytes()).hexdigest(),
    gt_sha256=hashlib.sha256(gtpath.read_bytes()).hexdigest(),roi_coverage=float((roi.mask>0).mean()),roi_border_ranges=border,
    first120_short_side_quantiles=np.percentile(short,[0,5,25,50,75,95,100]).tolist(),first120_inside_roi_boxes_below20=sum(x<20 for x in short),
    segments=segments,slice_size=1600,overlap=.2,window_count=len(windows),windows=windows,
    snapshots={f:str(out/f'gt_roi_frame{f:06d}.jpg') for f in samples})
save(out/'audit.json',res);cap.release()
print(json.dumps({k:v for k,v in res.items() if k not in ['windows','snapshots']},indent=2))
