"""Create the full same-run experiment from the audited extension runner."""
from pathlib import Path

s=Path('evaluate_1760_slices.py').read_text(encoding='utf-8')
s=s.replace('"""Add 1760 candidates with contemporaneous baseline and incumbent controls."""','"""Fresh full 24-arm calibration and validation; no prior candidate timing reuse."""')
s=s.replace("from pathlib import Path\n", "from pathlib import Path\nimport hashlib\nimport platform\n")
s=s.replace("OUT=Path('outputs/slicing_1760_soft085_lambda04')", "OUT=Path('outputs/all24_full_soft085_lambda04_20261204')")
old="""    schemes={name:cal['schemes'][name] for name in ['L640_R25','L1600_R20']}
    for r in [.15,.2,.25]:
        schemes[f'L1760_R{round(100*r)}']=[w for w in grid(5120,2700,1760,r) if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]"""
new="""    schemes={}
    for size in [640,800,960,1120,1280,1440,1600,1760]:
        for r in [.15,.2,.25]:
            schemes[f'L{size}_R{round(100*r)}']=[w for w in grid(5120,2700,size,r) if roi.mask[w['y']:w['y']+w['valid_h'],w['x']:w['x']+w['valid_w']].any()]
    assert len(schemes)==24
    for name,windows in cal['schemes'].items():assert schemes[name]==windows"""
assert old in s;s=s.replace(old,new)
s=s.replace('Three 1760 arms plus two freshly measured controls on each split. Previous other candidate results reused.','All24 arms freshly measured on both splits. No previous candidate predictions or timing reused. Frozen shifted reference reused.')
s=s.replace('1760 crop resized to640 network input. No old min_target_linear_scale gate applied in soft scoring.','Every crop resized to640 network input. No min_target_linear_scale gate applied in soft scoring.')
s=s.replace("    OUT.mkdir(exist_ok=True)","""    protocol['source_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,'mixed_slice/engine.py','mixed_slice/fusion.py','scene_slice/soft_selection.py','evaluate_slicing_gt.py']}
    protocol['environment']={'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'cpu_threads':4}
    OUT.mkdir(exist_ok=True)""")
s=s.replace("    results={}\n", "    results={}\n    run_start=time.time()\n")
s=s.replace("{'split':split,'completed':i+1,'total_per_split':100}","{'split':split,'completed':i+1,'total_per_split':100,'total_arms':24,'elapsed_seconds':time.time()-run_start}")
s=s.replace("if (i+1)%10==0:print(split,i+1,'/100',flush=True)","print(split,i+1,'/100',f'elapsed={time.time()-run_start:.1f}s',flush=True)")
old="""            old=read('outputs/soft_reference_selection_iou085_lambda05/summary.json')['calibration_ranking']
            combined={r['scheme']:dict(r,timing_source='previous') for r in old}
            combined.update({r['scheme']:dict(r,timing_source='current') for r in rows})"""
assert old in s;s=s.replace(old,"            combined={r['scheme']:dict(r,timing_source='current_full_run') for r in rows}")
s=s.replace("{'scheme':selected,'rule':protocol,'selected_before_validation_run':True}","{'scheme':selected,'windows':schemes[selected],'config':cfg,'rule':protocol,'selected_before_validation_run':True}")
s=s.replace('# 1760切片扩展实验','# 全部24组切片：统一标定与验证实验')
s=s.replace('新增1760的15%、20%、25%三组，并重测640+25%和1600+20%对照。其余19组标定结果沿用此前结果，跨运行时段速度差异须谨慎解释。','640、800、960、1120、1280、1440、1600、1760与15%、20%、25%全组合。全部24组本轮实测，不混用历史候选耗时。冻结参考沿用既有双网格结果。')
Path('evaluate_all24_slices.py').write_text(s,encoding='utf-8')
print('Created evaluate_all24_slices.py')
