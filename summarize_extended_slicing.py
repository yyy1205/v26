import json
from pathlib import Path
from scene_slice.policy import choose

OUT = Path('outputs/extended_1440_1600_full_pipeline_100')
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

old = read('outputs/shifted_reference_trial_100/summary.json')
new = read(OUT / 'summary.json')
protocol = read(OUT / 'protocol.json')
files = list((OUT / 'frames').glob('*.json'))
assert len(files) == 800
for frame in protocol['frames']:
    for scheme in protocol['schemes']:
        item = read(OUT / 'frames' / f'{frame:06d}_{scheme}.json')
        assert item['frame'] == frame and len(item['seconds']) == 3
        assert all(t > 0 for t in item['seconds'])
rows = {r['scheme']: dict(r, timing_source='previous_run') for r in old['rows']}
rows.update({r['scheme']: dict(r, timing_source='current_run') for r in new['rows']})
assert len(rows) == 21
rows = list(rows.values())
selected, reason = choose(rows)
best = next(r for r in rows if r['id'] == selected)
ref = next(r for r in rows if r['id'] == 'reference')
control = next(r for r in rows if r['scheme'] == 'L1280_R25')
checks = []
for scheme in ['L640_R25', 'L1280_R25']:
    a = next(r for r in old['rows'] if r['scheme'] == scheme)
    b = next(r for r in new['rows'] if r['scheme'] == scheme)
    checks.append(dict(scheme=scheme, old_ms=a['mean_seconds']*1000,
                       new_ms=b['mean_seconds']*1000,
                       counts_identical=all(a[k] == b[k] for k in ['human_tp','human_fp','human_fn']),
                       old_recovery=a['metrics']['reference_recovery'],
                       new_recovery=b['metrics']['reference_recovery']))
result = dict(selected=best['scheme'], reason=reason, rows=rows, controls=checks,
              verified_files=len(files), speedup_vs_640=ref['mean_seconds']/best['mean_seconds'],
              speedup_vs_1280=control['mean_seconds']/best['mean_seconds'],
              note='13 prior timing rows reused; six new arms and two controls measured now. Frozen shifted consensus reference. Human GT does not determine selection.')
(OUT/'combined_21_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
lines = ['# 扩展至1440和1600的切片实验', '',
         '同一100帧、ROI、最终轻量化剪枝微调模型、batch=8、网络输入640、FP32、输入置信度0.3、完整后处理。每组每帧重复测速3次。',
         '参考为冻结的640双网格一致性参考。选择规则不变：同类一对一IoU>0.8，参考恢复率≥99%，匹配IoU中位数和P10≥0.8；达标后选择耗时最低者。人工标注仅用于P/R审计。',
         f"合并21个候选后选择：**{best['scheme']}**。", '',
         '|方案|切片数|参考恢复率%|达标|P%|R%|误检FP|漏检FN|ms/原图|原图/s|测速来源|',
         '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|']
for r in rows:
    lines.append(f"|{r['scheme']}|{r['windows']}|{100*r['metrics']['reference_recovery']:.3f}|{r['metrics']['passes']}|{100*r['human_P']:.3f}|{100*r['human_R']:.3f}|{r['human_fp']}|{r['human_fn']}|{1000*r['mean_seconds']:.2f}|{1/r['mean_seconds']:.2f}|{r['timing_source']}|")
lines += ['', '耗时包括裁剪、预处理、模型预测、坐标映射、ROI过滤和完整后处理，不含视频解码、评估匹配和保存。P/R按人工标注、旋转框IoU≥0.5计算，不是mAP。',
          '13组沿用此前耗时，新增6组及640+25%、1280+25%两组对照本轮重测。下面记录对照变化：',
          '```json', json.dumps(checks, ensure_ascii=False, indent=2), '```',
          '这100帧已用于方案选择，结果属于当前场景开发集实验，尚未完成独立帧验证。参考一致性不是实际检测准确率。']
(OUT/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, ensure_ascii=False, indent=2))
for r in new['rows']:
    print(r['scheme'], r['metrics']['reference_recovery'], r['metrics']['passes'], r['human_P'], r['human_R'], r['human_fp'], r['human_fn'], 1000*r['mean_seconds'], 1/r['mean_seconds'])
