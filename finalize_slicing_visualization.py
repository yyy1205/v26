# -*- coding: utf-8 -*-
from pathlib import Path
import json
p=Path('outputs/slicing_visualization_20261204')
rows=json.loads((p/'summary.json').read_text(encoding='utf-8'))
audit=json.loads((p/'whole_raw_audit.json').read_text(encoding='utf-8'))
assert len(audit)==100
from mixed_slice.roi import ROI
q=json.loads((p/'protocol.json').read_text(encoding='utf-8'))
roi=ROI(q['config']['roi'],5120,2700)
assert sum(x['raw_count_at_conf03'] for x in audit)==2
assert not any(roi.contains({'xywhr':b}) for x in audit for b in x['boxes'])
report=p/'REPORT.md'
s=report.read_text(encoding='utf-8').replace('|whole|0.000|','|whole|—|')
s+='\n\n整图零检出复核：对全部100帧检查网络预测输出，在conf=0.3时共输出2个原始框（帧1887、1906），两个框中心均在ROI之外；ROI内原始预测框为0。因此ROI内零检出并非NMM或短边过滤造成。无预测时P分母为0，论文表格记为“—”；JSON中的P=0为数值计算约定。该结果仅适用于当前模型、场景、640输入及阈值，不代表提高整图输入尺寸后的表现。\n'
s+='\n可视化检查：四组PNG均已逐张检查，同帧和局部裁剪对齐，无标题裁切；PDF同期导出。代表帧为635、1741、3030，失败案例为2690。\n'
report.write_text(s,encoding='utf-8')
print('Latency reduction %',100*(1-rows[2]['mean_ms']/rows[1]['mean_ms']))
