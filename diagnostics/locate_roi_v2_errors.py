import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,pandas as pd
from run_fragment_ablation_30s import load_gt,ious,poly
from mixed_slice.roi import ROI

root=Path('outputs/scene2_0193_segment1_roi_v2_iou010');out=root/'fn_transfer_review';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());roi=ROI(p['detector']['roi'],3840,2160)
gt=load_gt(1125,roi,p['gt']);frames={f:{g['id']:g for g in gt[f]} for f in range(1125)}
changes=json.loads((root/'per_gt_miss_changes.json').read_text())
ids=[x['gt'] for x in changes['E_short_recovery'] if x['delta']>0]
names=['C_ios_area','E_short_recovery','F_full_recovery'];events={k:pd.read_csv(root/f'{k}_mot_events.csv') for k in names}
miss={k:set((int(e.FrameId),int(e.OId)) for e in es[es.Type=='MISS'].itertuples()) for k,es in events.items()}
records={k:{r['frame']:r for r in map(json.loads,(root/f'{k}.jsonl').open())} for k in names}
raw_events=json.loads((root/'E_short_recovery_recovery_events.json').read_text());det_events={}
for e in raw_events:
    if 'det_index' in e:det_events.setdefault((e['frame'],e['det_index']),[]).append(e)
policy=p['policies']['E_short_recovery']
def portal(point):
    x,y=point;best=(min(x,y,3839-x,2159-y),'image_edge')
    for region in policy['custom_entry_regions']:
        pts=np.array(region['points'],float)
        for a,b in zip(pts[:-1],pts[1:]):
            d=b-a;den=d@d
            if not den:continue
            q=a+np.clip((np.array(point)-a)@d/den,0,1)*d
            dist=float(np.linalg.norm(np.array(point)-q))
            if dist<best[0]:best=(dist,region['id'])
    return dict(distance=float(best[0]),nearest=best[1],allowed=roi.contains({'xywhr':[x,y]}) and best[0]<=80)

series={g:[] for g in ids}
for f in range(1125):
    selected=[g for g in ids if g in frames[f]]
    if not selected:continue
    ds=records['C_ios_area'][f]['detections']
    sim=ious([frames[f][g]['xywhr'] for g in selected],[d['xywhr'] for d in ds])
    for i,g in enumerate(selected):
        # Tracking evaluation matches geometry without a class constraint, so
        # use the same rule here; do not misreport class changes as no detection.
        valid=[j for j,d in enumerate(ds) if sim[i,j]>=.5]
        j=max(valid,key=lambda j:sim[i,j]) if valid else None
        det=None if j is None else ds[j]
        logs=[] if j is None else det_events.get((f,j),[])
        types=[x['type'] for x in logs]
        row=dict(frame=f,seconds=f/25,gt_box=frames[f][g]['xywhr'],det_index=j,
            conf=None if det is None else det['conf'],det_box=None if det is None else det['xywhr'],
            gt_cls=frames[f][g]['cls'],det_cls=None if det is None else det['cls'],
            portal=None if det is None else portal(det['xywhr'][:2]),log_types=types,
            E_miss=(f,g) in miss['E_short_recovery'],C_miss=(f,g) in miss['C_ios_area'],F_miss=(f,g) in miss['F_full_recovery'])
        series[g].append(row)
summary=[]
for g,rs in series.items():
    extra=[r for r in rs if r['E_miss'] and not r['C_miss']]
    first_det=next((r for r in rs if r['conf'] is not None),None)
    first_high=next((r for r in rs if r['conf'] is not None and r['conf']>=.7),None)
    entry=[r for r in rs if r['portal'] and r['portal']['allowed']]
    remembered=[r for r in rs if 'entry_remembered' in r['log_types']]
    deferred=[r for r in rs if 'internal_deferred' in r['log_types']]
    counts=dict(no_matched_detection=sum(r['conf'] is None for r in extra),low_conf=sum(r['conf'] is not None and r['conf']<.7 for r in extra),
        high_conf_deferred=sum(r['conf'] is not None and r['conf']>=.7 and 'internal_deferred' in r['log_types'] for r in extra),
        other=sum(r['conf'] is not None and r['conf']>=.7 and 'internal_deferred' not in r['log_types'] for r in extra))
    assert sum(counts.values())==len(extra)
    delta=next(x['delta'] for x in changes['E_short_recovery'] if x['gt']==g)
    row=dict(gt=g,delta=delta,gt_first=rs[0],gt_last_frame=rs[-1]['frame'],first_detection=first_det,first_high=first_high,
        entry_detections=len(entry),entry_remembered_detections=len(remembered),first_entry=entry[0] if entry else None,
        first_remembered=remembered[0] if remembered else None,first_deferred=deferred[0] if deferred else None,
        extra_FN_gross=len(extra),extra_FN_categories=counts,extra_first=extra[0] if extra else None)
    summary.append(row)
    print(json.dumps(dict(gt=g,delta=delta,firstGT=rs[0]['frame'],firstDet=None if first_det is None else [first_det['frame'],round(first_det['conf'],3),first_det['portal']],
        firstHigh=None if first_high is None else [first_high['frame'],round(first_high['conf'],3),first_high['portal']],entry=len(entry),remembered=len(remembered),counts=counts)),flush=True)
(out/'fn_diagnosis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
(out/'fn_frame_details.json').write_text(json.dumps(series,indent=2),encoding='utf-8')
pd.DataFrame([dict(gt=x['gt'],delta=x['delta'],first_gt_frame=x['gt_first']['frame'],first_detection_frame=None if x['first_detection'] is None else x['first_detection']['frame'],
    first_high_frame=None if x['first_high'] is None else x['first_high']['frame'],entry_detections=x['entry_detections'],entry_remembered=x['entry_remembered_detections'],**x['extra_FN_categories']) for x in summary]).to_csv(out/'fn_summary.csv',index=False,encoding='utf-8-sig')

# Full-frame spatial map and review sheets use actual video frames; no GT edits.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':11})
cap=cv2.VideoCapture(p['video'])
def read_frame(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
def base(ax,img):
    ax.imshow(img)
    for pol in roi.polygons:
        q=np.array(pol['pts']+[pol['pts'][0]]);ax.plot(q[:,0],q[:,1],c='yellow',lw=1)
    for reg in policy['custom_entry_regions']:
        q=np.array(reg['points']);ax.plot(q[:,0],q[:,1],c='#00ff88',lw=3)
    ax.set_xticks([]);ax.set_yticks([])
def draw_gt(ax,f,gids):
    for g in gids:
        if g not in frames[f]:continue
        q=poly(frames[f][g]['xywhr']);q=np.vstack([q,q[0]])
        ax.plot(q[:,0],q[:,1],c='#00ff00',lw=2)
        ax.text(q[0,0],q[0,1]-12,f'GT{g}',color='black',fontsize=11,bbox=dict(facecolor='#aaffaa',alpha=.9,pad=1))

fig,ax=plt.subplots(figsize=(17,10),layout='constrained');base(ax,read_frame(0))
for i,row in enumerate(summary):
    g=row['gt'];rs=series[g];xy=np.array([r['gt_box'][:2] for r in rs if r['E_miss'] and not r['C_miss']])
    if len(xy):ax.plot(xy[:,0],xy[:,1],c='#ff8855',alpha=.45,lw=2)
    r=row['extra_first'] or row['gt_first'];x,y=r['gt_box'][:2]
    ax.scatter(x,y,c='#ff3333',s=65,edgecolors='white',zorder=5)
    label_y=100+100*i
    ax.annotate(f"GT{g}：新增FN {row['delta']:+d}",(x,y),xytext=(1500,label_y),color='white',fontsize=11,
        bbox=dict(facecolor='black',alpha=.8,pad=3),arrowprops=dict(arrowstyle='-',color='white',lw=.8))
transfer=json.loads((root/'transfer_diagnosis.json').read_text())['F_full_recovery'][0]
tgt=frames[transfer['frame']][transfer['gt']]['xywhr'][:2]
ax.scatter(*tgt,s=250,marker='*',c='magenta',edgecolors='white',zorder=8)
ax.annotate('TRANSFER 38.52s\nGT34→GT77',tgt,xytext=(2850,1600),color='white',fontsize=13,
    bbox=dict(facecolor='#7a007a',alpha=.9,pad=4),arrowprops=dict(arrowstyle='->',color='magenta',lw=2))
ax.set_title('新 ROI 第一段：增加 FN 的车辆位置与剩余 TRANSFER',fontsize=17)
ax.set_xlabel('红点：首次“面积组匹配、短期组漏跟”的 GT 位置；橙线：此类漏跟位置轨迹；紫星：TRANSFER 位置。背景为第0帧。',fontsize=11)
fig.savefig(out/'fn_transfer_locations.png',dpi=170);plt.close(fig)

for row in summary:
    g=row['gt'];chosen=[row['first_detection'] or row['gt_first'],row['first_high'] or row['gt_first'],row['first_deferred'] or row['extra_first'] or row['gt_first']]
    fs=[r['frame'] for r in chosen]
    centers=np.array([frames[f][g]['xywhr'][:2] for f in fs]);lo=np.maximum(0,centers.min(0)-450);hi=np.minimum([3840,2160],centers.max(0)+450)
    fig,axs=plt.subplots(1,3,figsize=(21,7),layout='constrained')
    for ax,f,title in zip(axs,fs,['首次检测','首次高置信度检测','首次被记录为内部暂缓建轨']):
        base(ax,read_frame(f));draw_gt(ax,f,[g])
        for det in records['C_ios_area'][f]['detections']:
            if np.linalg.norm(np.array(det['xywhr'][:2])-np.array(frames[f][g]['xywhr'][:2]))<90:
                q=poly(det['xywhr']);q=np.vstack([q,q[0]]);ax.plot(q[:,0],q[:,1],c='#00ddff',lw=1)
                ax.text(q[2,0],q[2,1]+20,f"D {det['conf']:.2f}",color='#00ddff',fontsize=9,bbox=dict(facecolor='black',alpha=.7,pad=1))
        for name,color,prefix in [('C_ios_area','red','C'),('E_short_recovery','#dd55ff','E')]:
            for t in records[name][f]['tracks']:
                if np.linalg.norm(np.array(t[:2])-np.array(frames[f][g]['xywhr'][:2]))<90:
                    q=poly(t[:5]);q=np.vstack([q,q[0]]);ax.plot(q[:,0],q[:,1],c=color,lw=1.8)
                    ax.text(q[1,0],q[1,1]+30,f'{prefix} ID{int(t[5])}',color=color,fontsize=10,bbox=dict(facecolor='white',alpha=.8,pad=1))
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_title(f'{title}\nGT{g}, frame {f}, {f/25:.2f}s',fontsize=13)
    fig.suptitle(f"GT{g}：短期恢复相对面积优先新增 FN {row['delta']}；绿=GT，青=检测，红=C预测，紫=E预测",fontsize=15)
    fig.savefig(out/f'GT{g}_birth_review.png',dpi=140);plt.close(fig)

fs=[transfer['previous_match_frame'],transfer['frame'],min(1124,transfer['frame']+10)]
gids=[34,77];coords=np.array([frames[f][g]['xywhr'][:2] for f in fs for g in gids if g in frames[f]])
lo=np.maximum(0,coords.min(0)-450);hi=np.minimum([3840,2160],coords.max(0)+450)
fig,axs=plt.subplots(1,3,figsize=(22,7),layout='constrained')
for ax,f in zip(axs,fs):
    base(ax,read_frame(f))
    for g in gids:
        if g not in frames[f]:continue
        q=poly(frames[f][g]['xywhr']);q=np.vstack([q,q[0]])
        ax.plot(q[:,0],q[:,1],c='#00ff00',lw=2)
        ax.annotate(f'GT{g}',frames[f][g]['xywhr'][:2],xytext=(-120,-45),textcoords='offset points',
            color='black',fontsize=13,bbox=dict(facecolor='#aaffaa',alpha=.95,pad=3),arrowprops=dict(arrowstyle='->',color='#00ff00'))
    for t in records['F_full_recovery'][f]['tracks']:
        if int(t[5])==transfer['pred']:
            q=poly(t[:5]);q=np.vstack([q,q[0]]);ax.plot(q[:,0],q[:,1],c='red',lw=2)
            ax.annotate(f"Pred ID{transfer['pred']}",t[:2],xytext=(-135,55),textcoords='offset points',
                color='red',fontsize=12,bbox=dict(facecolor='white',alpha=.95,pad=3),arrowprops=dict(arrowstyle='->',color='red'))
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_title(f'frame {f}, {f/25:.2f}s',fontsize=14)
fig.suptitle('剩余 TRANSFER：GT34 → GT77；红=预测 ID395，绿=GT；左为上次匹配，中为恢复时刻，右为10帧后',fontsize=15)
fig.savefig(out/'TRANSFER_GT34_GT77.png',dpi=150);plt.close(fig);cap.release()
