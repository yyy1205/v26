"""Derive HBBs and exact pairwise intersections from existing OBB detections."""
from pathlib import Path
import json
import itertools
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent/'outputs/frame_46s_crop_yolo26s_direct'
data=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
source=Image.open(ROOT/'input.png').convert('RGB')
scale=2
im=source.resize((source.width*scale,source.height*scale),Image.Resampling.LANCZOS).convert('RGBA')
boxes=[]
for r in data['detections']:
    pts=np.array(r['points'])
    box=[*pts.min(axis=0),*pts.max(axis=0)]
    boxes.append((r,box))
intersections=[]
overlay=Image.new('RGBA',im.size)
fill=ImageDraw.Draw(overlay)
for (a,ba),(b,bb) in itertools.combinations(boxes,2):
    area=[max(ba[0],bb[0]),max(ba[1],bb[1]),min(ba[2],bb[2]),min(ba[3],bb[3])]
    if area[2]>area[0] and area[3]>area[1]:
        intersections.append({'ids':[a['id'],b['id']],'xyxy':area,'area_px2':(area[2]-area[0])*(area[3]-area[1])})
        fill.rectangle(tuple(v*scale for v in area),fill=(255,165,0,125))
im=Image.alpha_composite(im,overlay)
d=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',48)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',40)
for r,box in boxes:
    xy=tuple(v*scale for v in box)
    d.rectangle(xy,outline=(240,30,30),width=4)
    label=f"{r['class_name']} {r['confidence']:.2f}"
    x,y=xy[0],max(2,xy[1]-54)
    bounds=d.textbbox((x,y),label,font=small)
    d.rectangle(bounds,fill=(255,255,255,220))
    d.text((x,y),label,font=small,fill=(190,0,0))
for inter in intersections:
    a=inter['xyxy'];d.rectangle(tuple(v*scale for v in a),outline=(255,220,0),width=4)
    target=np.array([(a[0]+a[2])/2*scale,(a[1]+a[3])/2*scale])
    label='重叠部分'
    pos=(im.width-280,72)
    rect=[pos[0]-18,pos[1]-8,pos[0]+220,pos[1]+72]
    d.rectangle(rect,fill=(255,160,20),outline=(255,230,0),width=2)
    d.text(pos,label,font=font,fill=(0,0,0))
    start=np.array([rect[0]+60,rect[3]])
    d.line([tuple(start),tuple(target)],fill=(0,0,0),width=5)
    v=(target-start)/np.linalg.norm(target-start);normal=np.array([-v[1],v[0]])
    d.polygon([tuple(target),tuple(target-22*v+9*normal),tuple(target-22*v-9*normal)],fill=(0,0,0))
im.convert('RGB').save(ROOT/'hbb_overlap.png')
with (ROOT/'hbb_detections.txt').open('w',encoding='utf-8') as f:
    f.write('# id class_id confidence xmin ymin xmax ymax class_name; input image pixels\n')
    for r,b in boxes:
        coords=' '.join(f'{v:.3f}' for v in b)
        f.write(f"{r['id']} {r['class_id']} {r['confidence']:.6f} {coords} {r['class_name']}\n")
(ROOT/'hbb_overlap.json').write_text(json.dumps({'source':'results.json','method':'axis-aligned enclosing rectangles of existing OBBs','render_scale':scale,'intersections':intersections},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(intersections))
