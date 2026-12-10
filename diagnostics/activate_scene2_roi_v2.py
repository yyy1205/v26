"""Freeze the clarified four-portal ROI and prepare exact reusable raw detections."""
import json,sys,shutil,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from mixed_slice.roi import ROI
from mixed_slice.core import grid

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/scene2_0193_segment1_roi_v2_iou010'
OUT.mkdir(exist_ok=True);inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,o):Path(p).write_text(json.dumps(o,indent=2),encoding='utf-8')
data=read(ROOT/'configs/scene2_0193_roi_user_v2_draft.json')
pts=data['roi_polys_modes'][0]['pts'];assert Polygon(pts).is_valid
red=pts[pts.index([2134,840]):pts.index([2973,429])+1]
data['annotation_note']='User confirmed: remove blue-marked old ROI section; red line is the new ROI boundary. Green mark on red line designates the entire red line as the fourth entry/exit portal; three other green portals retained.'
roi_path=ROOT/'configs/scene2_0193_roi_user_v2.json';save(roi_path,data)
portals=read(ROOT/'configs/scene2_0193_portals_user_v2_draft.json')
regions=[dict(id='X1',name='entire_new_red_roi_boundary',points=red),*portals['entries']]
assert len(regions)==4 and len({r['id'] for r in regions})==4
portals.update(entries=regions,exits=regions,source='Final user clarification: all four marked regions are entries and exits; entire red boundary is included, not only its green marker.')
portal_path=ROOT/'configs/scene2_0193_portals_user_v2.json';save(portal_path,portals)
cfg=read(ROOT/'configs/scene2_0193_experiment.json')
cfg['roi']['path']=str(roi_path);cfg['exit_annotations']=str(portal_path)
save(ROOT/'configs/scene2_0193_experiment_roi_v2.json',cfg)
for path in [roi_path,portal_path]:shutil.copy2(path,inputs/path.name)
gt=ROOT/'outputs/scene2_0193_five_segments_entry80/inputs/mota02.xml';shutil.copy2(gt,inputs/gt.name)
cfg['roi']['path']=str(inputs/roi_path.name);cfg['exit_annotations']=str(inputs/portal_path.name)
save(inputs/'config.json',cfg)
for path in ['ultralytics/trackers/identity_recovery.py','run_segment2_ablation.py']:
    shutil.copy2(ROOT/path,inputs/Path(path).name)
new=ROI(cfg['roi'],3840,2160)
prior=ROOT/'outputs/scene2_0193_five_segments_entry80/segment1_0_45';oldp=read(prior/'protocol.json')
old=ROI(oldp['detector']['roi'],3840,2160)
windows=[w for w in grid(3840,2160,1600,.2) if new.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
subset=not np.any((new.mask>0)&(old.mask==0));same_windows=windows==oldp['windows']
proof=dict(new_roi_mask_subset_of_original=subset,identical_inference_windows=same_windows,
    model=cfg['model'],original_detector_settings=oldp['detector']['inference'],new_detector_settings=cfg['inference'],
    cache_reused=False,roi_sha256=hashlib.sha256((inputs/roi_path.name).read_bytes()).hexdigest(),
    entry_region_ids=[r['id'] for r in regions],exit_region_ids=[r['id'] for r in regions])
assert oldp['detector']['inference']==cfg['inference'] and oldp['detector']['model']==cfg['model']
cache=OUT/'cache';cache.mkdir(exist_ok=True)
if subset and same_windows:
    kept=total=0
    for f in range(1125):
        raw=read(prior/'cache'/f'{f:06d}.json');filtered=[d for d in raw if new.contains(d)]
        total+=len(raw);kept+=len(filtered);save(cache/f'{f:06d}.json',filtered)
    proof.update(cache_reused=True,frames=1125,original_raw_detections=total,new_roi_raw_detections=kept,
        method='Original raw detections are complete for a subset ROI and identical windows; re-filtered to NEW ROI before postprocessing, not copied postprocessed detections.')
save(OUT/'input_verification.json',proof)
cap=cv2.VideoCapture(cfg['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,2999);ok,bgr=cap.read();cap.release();assert ok
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(16,9),layout='constrained');ax.imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
shade=np.zeros((2160,3840,4));shade[new.mask==0]=[0,0,0,.45];ax.imshow(shade)
q=np.array(pts+[pts[0]]);ax.plot(q[:,0],q[:,1],color='yellow',lw=2)
for r in regions:
    q=np.array(r['points']);ax.plot(q[:,0],q[:,1],color='#00ff77',lw=4)
    xy=q[len(q)//2];label=r['id']+(' 整段红线：入口/出口' if r['id']=='X1' else ' 入口/出口')
    ax.annotate(label,xy,xytext=(-160,-50) if r['id']=='X1' else (-150,30),textcoords='offset points',fontsize=12,
        color='white',bbox=dict(facecolor='black',alpha=.8,pad=4),arrowprops=dict(arrowstyle='->',color='white'))
ax.set_title('实际实验 ROI：4 段指定入口/出口（X1 覆盖整段红色新边界）',fontsize=17)
ax.set_xlabel('黄色：其余 ROI 边界；绿色：指定入口/出口；阴影：ROI 外。入口带 80 px，出口带 60 px。',fontsize=12)
ax.set_xticks([]);ax.set_yticks([]);fig.savefig(OUT/'roi_portals_preview.png',dpi=160);plt.close(fig)
print(json.dumps(proof,indent=2),flush=True)
