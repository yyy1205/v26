"""Verify and report the full-grid recalibration, without new inference or reselection."""
import json
import math
import hashlib
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/scene2_0193_roi_v2_allwindows_soft085_lambda05_20261210'
OLD=ROOT/'outputs/scene2_0193_roi_v2_soft085_lambda04_20261209'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');old=read(OLD/'protocol.json')
    assert p['samples']==old['samples']
    assert not p['skip_roi_disjoint_windows'] and p['roi_detection_filtering']
    assert p['weight']==.5 and p['config']['inference']['batch_size']==8
    assert len(p['schemes']['L640_R15'])==28 and len(p['schemes']['L800_R15'])==18
    for field in ['model','video','inference','fusion','reference','candidates','sampling','benchmark']:
        assert p['config'][field]==old['config'][field],field
    assert (OUT/'inputs/roi.json').read_bytes()==(OLD/'inputs/roi.json').read_bytes()
    assert (OUT/'inputs/mota02.xml').read_bytes()==(OLD/'inputs/mota02.xml').read_bytes()
    checked=repeats=0
    for stage in ['calibration','validation']:
        files=list((OUT/stage/'frames').glob('*.json'))
        assert len(files)==2400
        for f in p['samples'][stage]:
            for name in p['schemes']:
                item=read(OUT/stage/'frames'/f'{f:06d}_{name}.json')
                assert item['frame']==f and len(item['seconds'])==3
                assert all(math.isfinite(t) and t>0 for t in item['seconds'])
                checked+=1;repeats+=len(item['seconds'])
    assert checked==4800 and repeats==14400
    assert len(list((OUT/'references').glob('*.json')))==100
    refs=[read(OUT/'references'/f'{f:06d}.json') for f in p['samples']['calibration']]
    assert all(r['reliable'] for r in refs)
    ranking=s['calibration_ranking'];val={r['scheme']:r for r in s['validation']}
    tref=next(r['mean_ms'] for r in ranking if r['scheme']=='L640_R25')
    for r in ranking:
        assert abs(r['score']-(r['soft_F1_percent']-.5*math.log2(r['mean_ms']/tref)))<1e-9
    assert ranking[0]['scheme']==s['selected']==read(OUT/'selected.json')['scheme']
    best04=max(ranking,key=lambda r:r['score_lambda04'])['scheme']
    hash_ok={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in p['source_sha256'].items()}
    assert all(hash_ok.values())
    for f in p['source_sha256']:
        dest=OUT/'inputs/source'/f
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    audit=dict(checked_records=checked,timing_repeats=repeats,same_samples_and_other_detector_settings=True,
        calibration_validation_disjoint=not bool(set(p['samples']['calibration'])&set(p['samples']['validation'])),
        source_hashes_verified=hash_ok,selected_lambda05=s['selected'],selected_lambda04=best04,
        reliable_reference_count=sum(len(r['reliable']) for r in refs),original_reference_count=sum(r['original_count'] for r in refs))
    save(OUT/'audit.json',audit)
    combined=[]
    for rank,r in enumerate(ranking,1):
        combined.append(dict(rank=rank,scheme=r['scheme'],windows=r['windows'],soft_F1_percent=r['soft_F1_percent'],
            calibration_ms=r['mean_ms'],speed_bonus_lambda05=r['score']-r['soft_F1_percent'],score_lambda05=r['score'],
            score_lambda04=r['score_lambda04'],validation=val[r['scheme']]))
    save(OUT/'combined_results.json',combined)
    lines=['# 0193新ROI：保留整图全部切片重新标定','',
        f"λ=0.5 选择：**{s['selected']}**；λ=0.4 同数据重评分选择：**{best04}**。",
        '保留所有整图切片，包括与ROI完全无交集的切片；候选与错位参考都采用此规则。检测结果仍按ROI过滤。',
        '模型输入640，batch=8，FP32，检测置信度0.3，完整后处理；与上一轮相同100帧标定、100帧验证，每组每帧实测3次，共14400次。',
        '评分：S=Q−0.5log₂(T/T640_R25)，Q为双网格参考软F1（百分制），软匹配IoU0.5–0.85，参考支持要求同类IoU>0.8。',
        '人工标注不参与选择；人工验证采用同类旋转IoU≥0.5。验证集此前已查看，本次属于同一开发场景的重复对照，不是新盲测。',
        '耗时包含切片、预处理、推理、坐标还原和完整后处理，不含解码、人工标注评估及保存。跨运行绝对耗时可能受到机器负载影响。',
        '', '|排名|配置|切片数|软F1 %|标定ms|速度加分λ0.5|分数λ0.5|分数λ0.4|验证P %|验证R %|验证F1 %|FP|FN|验证ms|',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in combined:
        v=r['validation']
        lines.append(f"|{r['rank']}|{r['scheme']}|{r['windows']}|{r['soft_F1_percent']:.3f}|{r['calibration_ms']:.2f}|{r['speed_bonus_lambda05']:.3f}|{r['score_lambda05']:.3f}|{r['score_lambda04']:.3f}|{v['P']*100:.3f}|{v['R']*100:.3f}|{v['F1']*100:.3f}|{v['FP']}|{v['FN']}|{v['mean_ms']:.2f}|")
    lines+=['',f"完整性：{checked}份逐帧记录、{repeats}次实测计时，全部源代码哈希一致。",
        '本轮只重新标定切片，没有重新运行跟踪，也没有覆盖先前跟踪配置。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))
    for r in combined:
        if r['rank']<=5 or r['scheme'] in ['L640_R15','L800_R15','L1440_R15','L1600_R20']:
            print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__':main()
