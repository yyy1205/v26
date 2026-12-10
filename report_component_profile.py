"""Generate the component-cost audit in Chinese from measured JSON artifacts."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/component_profile_20261125'
d=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
a=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
labels={'backbone':'主干','neck':'颈部（含SPPF/C2PSA）','head':'OBB检测头'}
lines=['# 检测网络分部开销审计','',
       '测试对象：200轮MobileNetV4模型，以及其20%局部通道剪枝后恢复训练模型。原权重与训练代码未改动。','',
       '## 统计口径','',
       f"设备：{d['device']}；PyTorch {d['torch']}；FP32。合成张量已驻留GPU，预热30次，统计60次。",
       '分区：模型0–3层为主干；4–17层为颈部（包含SPPF、C2PSA和多尺度融合）；18层为OBB26检测头。',
       '计算量使用THOP，按2 FLOPs/MAC计算。部分函数式注意力矩阵运算、解码及排序未完全计入，因此属于估算值。',
       '推理口径调用项目标准model.fuse()，包含其Conv-BN融合与one2many分支移除。MobileNet自定义Conv-BN不额外手动融合。',
       '分部耗时是插入CUDA事件后的流时间区间，含算子调度等待，并非纯CUDA核函数时间；与无插桩整体计时不要求完全相加一致。',
       '测速不含读图、切片、预处理、外部NMM/NMS或跟踪；OBB头内部解码和候选筛选包含在内。不等同于整图/视频端到端FPS。','',
       '## 关键发现：未参与前向传播的layer5','',
       'MobileNetV4构造了layer5，但forward仅执行到layer4。layer5含1,356,160个参数，占原始轻量模型保存参数的41.28%，其计算量为0。',
       '已在两个模型上分别用640/960/1280随机输入验证：仅在内存中将layer5替换为Identity，所有7个返回张量逐元素完全一致。',
       '这是未使用分支清理机会，不是新的剪枝算法，也不会减少已有前向计算量。当前未保存清理后的权重。','',
       '## 两种口径的总体复杂度','',
       '| 模型 | 保存参数M | 原始eval GFLOPs | 标准融合后参数M（含未用层） | 标准融合后GFLOPs | 融合后且排除未用层参数M |',
       '|---|---:|---:|---:|---:|---:|']
for n,m in d['models'].items():
    lines.append(f"| {n} | {m['stored_parameters']/1e6:.6f} | {m['stored_640']['gflops']:.6f} | {m['inference_parameters']/1e6:.6f} | {m['inference_640']['gflops']:.6f} | {a[n]['parameters_without_inactive_layer']/1e6:.6f} |")
lines+=['','原始eval计算了两个检测头分支；标准推理移除one2many。原始5.468/5.145 GFLOPs与推理4.790/4.468 GFLOPs属于不同口径，不能混表比较。',
        '','## 分部参数量与计算量（640×640，标准推理）','',
        '| 模型 | 部分 | 保存于融合模型的参数M | 执行路径参数M | GFLOPs | 计算占比 |',
        '|---|---|---:|---:|---:|---:|']
for n,m in d['models'].items():
    inv=m['inference_640']
    assert sum(r['parameters'] for r in inv['layers'])==m['inference_parameters']
    assert abs(sum(r['gflops'] for r in inv['layers'])-inv['gflops'])<1e-6
    for g in labels:
        rows=[r for r in inv['layers'] if r['group']==g]
        p=sum(r['parameters'] for r in rows)
        active=p-(inv['inactive_parameters'] if g=='backbone' else 0)
        f=sum(r['gflops'] for r in rows)
        lines.append(f"| {n} | {labels[g]} | {p/1e6:.6f} | {active/1e6:.6f} | {f:.6f} | {100*f/inv['gflops']:.2f}% |")
lines+=['','## 分部时间（均值，ms/批次）','',
        '| 模型 | 输入 | batch | 主干 | 颈部 | 检测头 | 无插桩整体 | 整体P95 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
for n,m in d['models'].items():
    for b in m['benchmarks']:
        v=b['groups']
        lines.append(f"| {n} | {b['size']} | {b['batch']} | {v['backbone']['mean_ms']:.3f} | {v['neck']['mean_ms']:.3f} | {v['head']['mean_ms']:.3f} | {b['whole_cuda']['mean_ms']:.3f} | {b['whole_cuda']['p95_ms']:.3f} |")
lines+=['','## 轻量模型主干内部计算量','', '| 模块 | GFLOPs |', '|---|---:|']
for r in d['models']['light_200']['inference_640']['operation_tree']:
    if r['path'].startswith('model.0.backbone.') and r['path'].count('.')==3:
        lines.append(f"| {r['path']} | {r['gflops']:.6f} |")
lines+=['','## 轻量模型各层明细（标准推理，640）','',
        '| 层 | 类型 | 参数量 | GFLOPs |', '|---:|---|---:|---:|']
for r in d['models']['light_200']['inference_640']['layers']:
    lines.append(f"| {r['index']} | {r['module']} | {r['parameters']} | {r['gflops']:.6f} |")
lines+=['','## 对下一步的判断','',
        '1. 主干约占标准推理计算量63.1%，batch16主干约占分部时间总和67.2%，因此不能预设瓶颈已转移到颈部。',
        '2. 主干layer3与layer4合计约1.841 GFLOPs，占主干约60.9%。若研究剪枝分配，应重点检查这两阶段，同时用检测精度敏感性决定能否剪。',
        '3. 颈部占计算量约24.3%，batch1分部耗时不可忽略。第11层高分辨率C3k2约0.354 GFLOPs，是颈部最大单层计算项。',
        '4. 第12、15层普通下采样卷积合计约0.265 GFLOPs，占全网约5.54%。只替换这两层，理论计算收益上限有限，不能期待大幅降低全网计算。',
        '5. 现有剪枝仅压缩主干；颈部和检测头复杂度完全相同。640单张测速没有稳定加速证据，batch16及1280单张在本次测量中改善，但需要交错多轮测试才能精确量化。',
        '6. 优先区分部署清理与算法研究：未使用层清理可缩小模型；进一步轻量化的候选方向是主干敏感性约束的剪枝分配，或高分辨率颈部模块优化。开销统计本身不能证明任何结构替换保持精度。','',
        '完整原始数据：results.json；未使用层核验及补充分段计时：audit.json。']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines[:40]))
