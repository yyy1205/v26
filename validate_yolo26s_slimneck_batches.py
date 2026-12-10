"""Supplement only the original-backbone SlimNeck model, full validation at four batches."""
import argparse
import json
import subprocess
import sys
import validate_seven_full_batches as base

OUT=base.ROOT/'outputs/yolo26s_slimneck_batches_20261202'
NAME='yolo26s_slimneck'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,choices=(1,8,16,32))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.batch:
        base.OUT=OUT
        base.RUNS={NAME:'runs/obb/exp_yolo26s_slimneck_scratch200_manual/weights/best.pt'}
        base.worker(NAME,args.batch)
        return
    for b in (1,8,16,32):
        if not (OUT/f'{NAME}_b{b}.json').exists():
            subprocess.run([sys.executable,__file__,'--batch',str(b)],check=True,cwd=base.ROOT)
    rows=[json.loads((OUT/f'{NAME}_b{b}.json').read_text()) for b in (1,8,16,32)]
    assert len({r['manifest_sha256'] for r in rows})==1
    assert all(r['images']==6003 for r in rows)
    lines=['# YOLO26s＋SlimNeck 多批次补充实验','',
           '仅测试原始 YOLO26s 主干＋SlimNeck；每组完整验证 6003 张图片，RTX4060Ti16GB、FP32、640×640、rect=False、conf=0.001、IoU=0.7，预热30批。',
           '每组独立进程；每批次仅一轮完整验证，未计算重复运行置信区间。不同于历史模型测试的日期，不应将微小差异解释为稳定加速。',
           '', '|batch|P %|R %|mAP50 %|mAP50–95 %|纯推理 ms/张|检测 ms/张|吞吐量 张/s|整批检测延迟估算 ms|峰值显存 MiB|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        values=[100*r['metrics'][k] for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)')]
        values += [r['speed_ms_per_image']['inference'],r['detector_ms_per_image'],r['detector_images_s'],r['batch']*r['detector_ms_per_image'],r['allocated_peak_mib']]
        lines.append('|'+str(r['batch'])+'|'+'|'.join(f'{v:.3f}' for v in values)+'|')
    lines+=['','检测耗时包含预处理、前向推理与后处理，不含读图、指标计算、切片、合并或跟踪；吞吐量按检测阶段耗时计算。整批延迟为每张均值乘以batch的估计。峰值显存为PyTorch allocated。','',
            '原始报告和权重均未修改。该模型参数量8.862688M、融合后计算量18.822016 GFLOPs、权重18.238374 MB，引用此前结构统计。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
