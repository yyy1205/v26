"""Audit annotation continuity versus an ID value being reused after a gap."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_fragment_ablation_30s import poly

root=Path('outputs/scene2_0193_segment1_roi_v2_iou010');out=root/'gt34_gt77_audit';out.mkdir(exist_ok=True)
p=json.loads((root/'protocol.json').read_text());xml=ET.parse(p['gt']).getroot()
gt={34:{},77:{}};outside={34:[],77:[]}
for track in xml.findall('track'):
    gid=int(track.get('id'))
    if gid not in gt:continue
    for b in track.findall('box'):
        f=int(b.get('frame'))
        if f>=1125:continue
        if b.get('outside')=='1':outside[gid].append(f);continue
        x1,y1,x2,y2=[float(b.get(k)) for k in ['xtl','ytl','xbr','ybr']]
        gt[gid][f]=[(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,np.deg2rad(float(b.get('rotation',0)))]
records={r['frame']:r for r in map(json.loads,(root/'F_full_recovery.jsonl').open())}
pred={f:t for f,r in records.items() for t in r['tracks'] if int(t[5])==395}
def ranges(fs):
    rs=[]
    for f in sorted(fs):
        if rs and rs[-1][1]==f-1:rs[-1][1]=f
        else:rs.append([f,f])
    return rs
summary=dict(prediction_395_visible_ranges=ranges(pred),
    gt34_visible_ranges=ranges(gt[34]),gt77_visible_ranges=ranges(gt[77]),
    gt34_outside_nodes=outside[34],gt77_outside_nodes=outside[77],
    pred395_last_before_recovery=max(f for f in pred if f<963),
    shared_gt_frames=len(set(gt[34])&set(gt[77])),
    coordinates={str(f):{str(g):gt[g].get(f) for g in gt} for f in [0,300,342,343,400,600,800,950,963]})
summary['largest_adjacent_gt_center_steps']={}
for g in gt:
    fs=sorted(gt[g]);steps=[dict(frame=f,previous_frame=prev,distance=float(np.linalg.norm(np.array(gt[g][f][:2])-gt[g][prev][:2]))) for prev,f in zip(fs,fs[1:]) if f==prev+1]
    summary['largest_adjacent_gt_center_steps'][str(g)]=sorted(steps,key=lambda e:-e['distance'])[:5]
log=json.loads((root/'F_full_recovery_recovery_events.json').read_text())
summary['identity395_events']=[e for e in log if e.get('id')==395 and e['type'] in ['archived','recovered','custom_exit_confirmed','exit_removed']]
(out/'audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':11})
fig,ax=plt.subplots(figsize=(14,3.5),layout='constrained')
for y,(name,fs,color) in enumerate([('GT34',gt[34],'#228833'),('GT77',gt[77],'#4477aa'),('预测 ID395',pred,'#cc3311')]):
    for lo,hi in ranges(fs):ax.broken_barh([(lo/25,(hi-lo+1)/25)],(y-.2,.4),facecolors=color)
ax.set_yticks([0,1,2],['GT34','GT77','预测 ID395']);ax.set_xlim(0,45);ax.set_xlabel('视频时间 / 秒')
ax.axvline(342/25,c='gray',ls='--');ax.axvline(963/25,c='gray',ls='--')
ax.text(342/25,2.35,'13.68s',ha='center');ax.text(963/25,2.35,'38.52s',ha='center')
ax.set_title('同一个预测 ID 数值，不代表中间一直输出了该目标');ax.spines[['right','top']].set_visible(False)
fig.savefig(out/'presence_timeline.png',dpi=160);plt.close(fig)
cap=cv2.VideoCapture(p['video']);fs=[342,400,600,800,950,963]
fig,axs=plt.subplots(2,3,figsize=(21,12),layout='constrained')
for ax,f in zip(axs.flat,fs):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    for gid,color in [(34,'#00ff00'),(77,'#00ddff')]:
        if f not in gt[gid]:continue
        b=gt[gid][f];q=poly(b);q=np.vstack([q,q[0]])
        ax.plot(q[:,0],q[:,1],c=color,lw=2)
        offset=(-150,-65) if gid==34 else (-120,70)
        ax.annotate(f'GT{gid}',b[:2],xytext=offset,textcoords='offset points',color='black',fontsize=13,
            bbox=dict(facecolor=color,alpha=.95,pad=3),arrowprops=dict(arrowstyle='->',color=color,lw=1.5))
    if f in pred:
        t=pred[f];q=poly(t[:5]);q=np.vstack([q,q[0]]);ax.plot(q[:,0],q[:,1],c='red',lw=2)
        ax.annotate('预测 ID395',t[:2],xytext=(-160,-10),textcoords='offset points',fontsize=12,color='red',
            bbox=dict(facecolor='white',alpha=.95,pad=3),arrowprops=dict(arrowstyle='->',color='red'))
    ax.set_xlim(1700,3840);ax.set_ylim(2160,950);ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(f'frame {f} / {f/25:.2f}s；ID395'+(' 有输出' if f in pred else ' 无输出'),fontsize=13)
fig.suptitle('GT34、GT77 与预测 ID395 的连续性复核：绿色 GT34，青色 GT77，红色预测框',fontsize=17)
fig.savefig(out/'GT34_GT77_sequence.png',dpi=150);plt.close(fig);cap.release()
