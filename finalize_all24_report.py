from pathlib import Path
import json

d=Path('outputs/all24_full_soft085_lambda04_20261204')
s=json.loads((d/'summary.json').read_text(encoding='utf-8'))
a=json.loads((d/'audit.json').read_text(encoding='utf-8'))
lines=['','## 完整性核对与测速解释','',
       '已核对4800份逐帧记录、14400次实际检测计时。标定与验证帧无交集，全部24组验证TP/FP/FN与历史同配置结果一致。',
       f"标定前两名综合分差仅为{a['top_score_gap']:.8f}，数值选择为1600+20%，但不能据此声称它稳定优于640+15%。",
       '本轮存在运行时段耗时波动，所有原始记录均保留，未剔除慢样本。标定与验证耗时分别统计，不能直接混用。',
       '以下P95基于每组100帧×3次共300次计时；平均耗时及P95均不含解码、跟踪和保存。','',
       '|配置|验证平均ms|验证P95 ms|','|---|---:|---:|']
for r in s['validation']:lines.append(f"|{r['scheme']}|{r['mean_ms']:.2f}|{r['p95_ms']:.2f}|")
p=d/'REPORT.md';text=p.read_text(encoding='utf-8');marker='\n## 完整性核对与测速解释'
text=text.split(marker)[0];p.write_text(text+'\n'+'\n'.join(lines),encoding='utf-8')
