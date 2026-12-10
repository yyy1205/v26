"""Audit restored identities with GT only after frozen tracking has completed."""
import json
import argparse
from pathlib import Path
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=Path('outputs/identity_recovery_slim1600r20_8d'))
root=parser.parse_args().out
s=json.loads((root/'summary.json').read_text(encoding='utf-8'))
events=json.loads((root/'recovery_events.json').read_text())
mot=pd.read_csv(root/'recovery_mot_events.csv')
matches=mot[mot.Type.isin(['MATCH','SWITCH'])]
audit=[]
for e in events:
    if e['type']!='recovered':continue
    prior=matches[(matches.HId==e['id'])&(matches.FrameId<e['frame'])]
    now=matches[(matches.HId==e['id'])&(matches.FrameId==e['frame'])]
    before=None if prior.empty else int(prior.iloc[-1].OId)
    after=None if now.empty else int(now.iloc[0].OId)
    future=matches[(matches.HId==e['id'])&(matches.FrameId>=e['frame'])]
    next_gt=None if future.empty else int(future.iloc[0].OId)
    audit.append(dict(e,previous_gt=before,recovered_gt=after,
        last_gt_match_frame=None if prior.empty else int(prior.iloc[-1].FrameId),
        same_gt=before is not None and before==after,
        same_gt_at_next_match=before is not None and before==next_gt,
        next_matched_gt=next_gt,next_match_frame=None if future.empty else int(future.iloc[0].FrameId),
        gt_identity_conflict=next_gt is not None and before is not None and next_gt!=before))
(root/'recovery_gt_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
lines=['# 面积优选＋8维：独立身份恢复验证','',
       '同一0037视频前900帧；MobileNetV4＋SlimNeck剪枝微调模型，1600切片、20%重叠、输入640。复用C组检测缓存。',
       '正常高分、低分、未确认轨迹的关联代码及代价保持不变。普通ReID开关关闭，额外ReID仅由末端恢复阶段调用。',
       f"原基线逐帧复现（允许ID编号重映射）：{s['baseline_reproduces_saved_tracks']}。",'',
       '|方法|MOTA %|IDF1 %|IDSW|Frag|FP|FN|跟踪含恢复 ms/帧|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for name,m in s['results'].items():
    lines.append(f"|{name}|{m['mota']*100:.4f}|{m['idf1']*100:.4f}|{int(m['num_switches'])}|{int(m['num_fragmentations'])}|{int(m['num_false_positives'])}|{int(m['num_misses'])}|{m['ms_per_frame']:.2f}|")
lines+=['','## 恢复事件的事后GT核查','', '|帧（从0开始）|原ID|此前GT|后续首次匹配GT|后续身份一致|来自长期池|相似度|', '|---|---:|---:|---:|---|---|---:|']
for e in audit:lines.append(f"|{e['frame']}|{e['id']}|{e['previous_gt']}|{e['next_matched_gt']}|{e['same_gt_at_next_match']}|{e['from_dormant']}|{e['similarity']:.4f}|")
transfers={name:int((pd.read_csv(root/f'{name}_mot_events.csv').Type=='TRANSFER').sum()) for name in ['baseline','recovery']}
transfer_details={name:pd.read_csv(root/f'{name}_mot_events.csv').query("Type == 'TRANSFER'")[['FrameId','OId','HId']].to_dict('records') for name in ['baseline','recovery']}
correction_note = ('用户已确认GT134和GT135为同一辆车。修正版将完整GT135并入GT134，保留原有框、outside标志及缺失帧；原始XML保留。基线与恢复方案均使用修正GT重新评价，预测轨迹及参数未改动。第460帧本身无GT匹配，至第464帧首次匹配修正后的GT134；两次恢复后续身份均一致。详见gt_correction.json。'
                   if 'gt_correction' in s else
                   '第二次恢复：第460帧复用此前匹配GT134的ID，第464帧开始匹配GT135。此处保留原始GT评分；用户后续确认134/135为同一车辆，修正后的正式比较见corrected_gt134_135/REPORT.md。')
if '155' in s.get('gt_correction',{}).get('mapping',{}):
    correction_note += ' 本版另将GT155合并到GT480，修正第814帧的GT身份分段。'
    if 'geometry_repair' in s['gt_correction']:
        correction_note += ' GT480第797～813帧采用现有GT第796/814帧之间的线性插值修复，并逐帧查看原视频裁剪核查；恢复809～813帧共5个可见标注。没有使用预测框生成GT。修复前后图见gt480_repair_sheet1.jpg、gt480_repair_sheet2.jpg，完整修订见gt_correction.json。'
    else:
        correction_note += ' 这里只修正身份；第800～808帧附近框缩短、809～813帧缺标仍保留，未用预测框代替GT。'
lines+=['',f"事件计数：{s['event_counts']}；片段结束长期池数量：{s['dormant']}。",
        f"MOT TRANSFER事件：{transfers}。IDSW为0不等于没有跨GT身份复用。",
        f"TRANSFER明细：{transfer_details}。",
        correction_note,'',
        '## 范围与限制','',
        '- 当前是开发片段验证；GT仅参与评估，没有用于恢复候选或参数选择。',
        '- 所有ROI边界采用60px带近似入口；出口以边界附近向外运动预测判断，尚未单独标注实际出入口。',
        '- 超过120帧Lost但未判定离开的身份留在长期池；长期状态不参与正常IoU匹配。',
        '- 内部无法恢复的检测不创建正式ID；如出现，造成的漏检照常计入，不回填历史结果。',
        '- 长期恢复不要求陈旧位置IoU过阈值；短期恢复使用预测ProbIoU作为外观评分辅助。',
        '- ReID比较阈值0.65、候选差距0.03，第一版固定参数，不代表已验证的最优参数。',
        '- 如恢复事件均来自短期Lost，本视频不能证明超时长期恢复有效；长期身份归档与恢复另有单元测试。',
        '- 时间包含轨迹裁剪存储、正常跟踪和触发的ReID，不含检测、视频解码、GT评价；单次顺序回放计时。']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(summary=s,audit=audit),indent=2))
