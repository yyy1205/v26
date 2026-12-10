"""Spatial audit of first-segment TRANSFERs; no GT or tracking changes."""
import json,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

BASE=Path('outputs/scene2_0193_five_segments_entry80/segment1_0_45')
NEW=Path('outputs/scene2_0193_segment1_iou010')
OUT=NEW/'spatial_transfer_review';OUT.mkdir(exist_ok=True)
p=json.loads((NEW/'protocol.json').read_text())
gt={}
for t in ET.parse(p['gt']).getroot().findall('track'):
    gid=int(t.get('id'))
    for b in t.findall('box'):
        f=int(b.get('frame'))
        if f>=1125 or b.get('outside','0')!='0':continue
        gt[gid,f]=[(float(b.get('xtl'))+float(b.get('xbr')))/2,(float(b.get('ytl'))+float(b.get('ybr')))/2]
cap=cv2.VideoCapture(p['video']);ok,bgr=cap.read();assert ok
image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);cap.release()
rows=[];groups=[]
for version,root in [('before',BASE),('iou010',NEW)]:
    for name in ['E_short_recovery','F_full_recovery']:
        key=version+'_'+name;ev=pd.read_csv(root/f'{name}_mot_events.csv')
        matches=ev[ev.Type.isin(['MATCH','SWITCH'])]
        rec=[x for x in json.loads((root/f'{name}_recovery_events.json').read_text()) if x['type']=='recovered']
        subset=[]
        for i,e in enumerate(ev[ev.Type=='TRANSFER'].itertuples(),1):
            f,tid,g=int(e.FrameId),int(e.HId),int(e.OId)
            history=matches[(matches.HId==tid)&(matches.FrameId<f)]
            old=int(history.iloc[-1].OId);prev=int(history.iloc[-1].FrameId)
            x,y=gt[g,f];sx,sy=gt[old,prev]
            history_recovery=[r for r in rec if r['id']==tid and r['frame']<=f]
            r=history_recovery[-1] if history_recovery else None
            row=dict(group=key,index=i,frame=f,seconds=f/25,old_gt=old,new_gt=g,pred=tid,x=x,y=y,
                previous_match_frame=prev,source_x=sx,source_y=sy,
                dormant=r['from_dormant'] if r else None,recovery_frame=r['frame'] if r else None)
            subset.append(row);rows.append(row)
        groups.append((key,subset))
pd.DataFrame(rows).to_csv(OUT/'event_positions.csv',index=False,encoding='utf-8-sig')

def neighborhood(points,radius,mask=None):
    a=np.array(points)
    distance=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=2)
    available=np.ones(len(a),bool) if mask is None else mask
    count=((distance<=radius)&available[None,:]).sum(1)
    k=int(count.argmax());members=np.flatnonzero((distance[k]<=radius)&available)
    return a[k],members

stats={}
for key,events in groups:
    points=[(e['x'],e['y']) for e in events]
    sensitivity=[]
    for radius in [100,150,200,300]:
        center,members=neighborhood(points,radius)
        sensitivity.append(dict(radius_px=radius,count=len(members),total=len(events),percent=100*len(members)/len(events),center=center.tolist(),event_indices=[events[i]['index'] for i in members]))
    remaining=np.ones(len(events),bool);hotspots=[]
    for _ in range(min(3,len(events))):
        if not remaining.any():break
        center,members=neighborhood(points,200,remaining)
        hotspots.append(dict(center=center.tolist(),count=len(members),event_indices=[events[i]['index'] for i in members]))
        remaining[members]=False
    stats[key]=dict(total=len(events),sensitivity=sensitivity,hotspots=hotspots,top3_count=sum(x['count'] for x in hotspots))
    print(key,json.dumps(stats[key]),flush=True)

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'svg.fonttype':'none','pdf.fonttype':42,'font.size':10})
titles=['原规则：短期恢复','原规则：含长期池','ProbIoU≥0.10：短期恢复','ProbIoU≥0.10：含长期池']
fig,axes=plt.subplots(2,2,figsize=(18,11),layout='constrained')
for ax,(key,events),title in zip(axes.flat,groups,titles):
    ax.imshow(image);a=np.array([[e['x'],e['y']] for e in events])
    ax.scatter(a[:,0],a[:,1],c='#e34a33',s=40,edgecolors='white',linewidths=.7,zorder=3)
    for e in events:
        ax.annotate(str(e['index']),(e['x'],e['y']),xytext=(4,5),textcoords='offset points',fontsize=7,color='white',bbox=dict(facecolor='black',alpha=.55,pad=.25,edgecolor='none'))
    for i,h in enumerate(stats[key]['hotspots']):
        center=h['center'];ax.add_patch(Circle(center,200,fill=False,color=['#00ffff','#ffe066','#b5e48c'][i],lw=1.7))
        inside=int((np.linalg.norm(a-np.asarray(center),axis=1)<=200).sum())
        ax.text(center[0],center[1]-220,f"H{i+1}: {inside}/{len(events)}",ha='center',color='black',fontsize=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=2))
    top=stats[key]['sensitivity'][2]
    ax.set_title(f"{title}（{len(events)} 次）\n最密集 200 px 邻域：{top['count']}/{len(events)} = {top['percent']:.1f}%",fontsize=12)
    ax.set_xlim(0,3840);ax.set_ylim(2160,0);ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('第一段 0–45 s：TRANSFER 发生位置分布',fontsize=18)
fig.supxlabel('点：当帧接收旧 ID 的 GT 中心；编号：组内时间顺序。圆半径 200 原图像素，交叠圆计数不可相加；背景为第 0 帧。',fontsize=11)
fig.savefig(OUT/'transfer_locations.png',dpi=160)
fig.savefig(OUT/'transfer_locations.pdf')
plt.close(fig)

for key,events in groups[2:]:
    fig,ax=plt.subplots(figsize=(16,9),layout='constrained');ax.imshow(image)
    for e in events:
        ax.annotate('',(e['x'],e['y']),(e['source_x'],e['source_y']),arrowprops=dict(arrowstyle='->',color='#ffff00',lw=1.5,alpha=.8))
        ax.scatter(e['source_x'],e['source_y'],s=65,facecolors='none',edgecolors='#00ffff',lw=1.5)
        ax.scatter(e['x'],e['y'],s=65,c='#e34a33',edgecolors='white')
    lines=[f"#{e['index']:02d}  {e['seconds']:5.2f}s  GT{e['old_gt']}→GT{e['new_gt']}  {'长期池' if e['dormant'] else '短期'}" for e in events]
    ax.text(40,70,'\n'.join(lines),va='top',fontsize=10,color='white',bbox=dict(facecolor='black',alpha=.8,pad=8))
    clustered=stats[key]['hotspots'][0]['event_indices'] if len(events)>1 else []
    for e in events:
        if e['index'] in clustered:
            offset=clustered.index(e['index'])
            ax.annotate(f"#{e['index']:02d}",(e['x'],e['y']),xytext=(2900,480+75*offset),textcoords='data',
                color='white',fontsize=10,arrowprops=dict(arrowstyle='-',color='white',lw=.8),bbox=dict(facecolor='black',alpha=.8,pad=2))
        else:
            ax.annotate(f"#{e['index']}",(e['x'],e['y']),xytext=(6,8),textcoords='offset points',color='white',fontsize=10,bbox=dict(facecolor='black',alpha=.65,pad=1))
    ax.set_title(('短期恢复' if 'E_short' in key else '含长期池')+'：加入门槛后剩余 TRANSFER',fontsize=16)
    ax.set_xlabel('青色空心圆：旧 ID 上次匹配位置；红点：TRANSFER 目标位置；黄箭头：ID 转移方向（不是车辆运动轨迹）。',fontsize=11)
    ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(OUT/f'{key}_arrows.png',dpi=160);plt.close(fig)

key,events=groups[-1]
cluster=stats[key]['hotspots'][0];selected=[e for e in events if e['index'] in cluster['event_indices']]
fig,ax=plt.subplots(figsize=(14,8),layout='constrained');ax.imshow(image)
for i,e in enumerate(selected):
    ax.annotate('',(e['x'],e['y']),(e['source_x'],e['source_y']),arrowprops=dict(arrowstyle='->',color='#ffff00',lw=2))
    ax.scatter(e['source_x'],e['source_y'],s=75,facecolors='none',edgecolors='#00ffff',lw=2)
    ax.scatter(e['x'],e['y'],s=75,c='#e34a33',edgecolors='white')
    ax.annotate(f"#{e['index']:02d}  {e['seconds']:.2f}s  GT{e['old_gt']}→GT{e['new_gt']}",
        (e['x'],e['y']),xytext=(2670,630+i*55),color='white',fontsize=11,
        arrowprops=dict(arrowstyle='-',color='white',lw=.8),bbox=dict(facecolor='black',alpha=.85,pad=3))
ax.add_patch(Circle(cluster['center'],100,fill=False,color='#00ffff',lw=2,ls='--'))
ax.set_xlim(1950,3330);ax.set_ylim(1180,480);ax.set_xticks([]);ax.set_yticks([])
ax.set_title('加入门槛后：8/11 次 TRANSFER 集中在弯道接入位置（虚线圆半径 100 原图像素）',fontsize=15)
ax.set_xlabel('红点：TRANSFER 当帧目标中心；青色空心圆：旧 ID 上次匹配位置；黄色箭头：ID 转移方向。背景为第 0 帧。',fontsize=11)
fig.savefig(OUT/'remaining_hotspot_zoom.png',dpi=180);plt.close(fig)
(OUT/'spatial_summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
(OUT/'figure_contract.json').write_text(json.dumps(dict(
    question='Are TRANSFER event target positions concentrated?',conclusion='Descriptive spatial concentration; inspect computed neighborhoods before interpreting.',
    evidence='Four separate event groups; 100/150/200/300 pixel radius sensitivity; first-frame background; remaining-event source-target arrows.',
    archetype='image plate + quant',backend='python',units='native image pixels, no physical calibration',
    statistic='Largest event-centered circular neighborhood; top3 greedily remove assigned events; groups never pooled.',
    export='PNG/PDF and CSV/JSON source data',limitations='Single45s segment; descriptive only; GT split not automatically adjudicated; no camera registration; arrows do not represent physical trajectories.'),indent=2),encoding='utf-8')
