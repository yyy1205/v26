"""Fresh four-arm full validation for the original-backbone SlimNeck ablation."""
import argparse
import csv
import json
import subprocess
import sys
from copy import deepcopy
import validate_seven_full_batches as validation

ROOT=validation.ROOT
OUT=ROOT/'outputs/slimneck_ablation_20261201'
RUNS={
 'yolo26s':validation.RUNS['yolo26s'],
 'yolo26s_slimneck':'runs/obb/exp_yolo26s_slimneck_scratch200_manual/weights/best.pt',
 'mobilenetv4':validation.RUNS['mobilenetv4'],
 'mobilenetv4_slimneck':validation.RUNS['slimneck'],
}
LABELS=['YOLO26s','YOLO26s＋SlimNeck','MobileNetV4','MobileNetV4＋SlimNeck']


def costs(name):
 from prune_mobilenetv4_obb import YOLO,torch
 from thop import profile
 torch.set_num_threads(4)
 path=ROOT/RUNS[name]
 model=YOLO(str(path)).model.float().eval()
 count=sum(p.numel() for p in model.parameters())
 model.fuse(verbose=False)
 with torch.inference_mode():
  macs,_=profile(model,inputs=(torch.zeros(1,3,640,640),),verbose=False)
 training=path.parent.parent/'results.csv'
 if name=='mobilenetv4':
  training=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200/results.csv'
 with training.open(encoding='utf-8-sig') as f:
  history=list(csv.DictReader(f))
 best=max(history,key=lambda r:float(r['metrics/mAP50-95(B)']))
 return dict(parameters=count,fused_gflops=2*macs/1e9,file_mb=path.stat().st_size/1e6,
             training_epochs=len(history),best_training_row=best)


def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=list(RUNS));args=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 if args.model:
  validation.OUT=OUT;validation.RUNS=RUNS
  validation.worker(args.model,8)
  (OUT/f'{args.model}_costs.json').write_text(json.dumps(costs(args.model),indent=2))
  return
 for name in RUNS:
  subprocess.run([sys.executable,__file__,'--model',name],check=True,cwd=ROOT)
 rows=[]
 for label,name in zip(LABELS,RUNS):
  r=json.loads((OUT/f'{name}_b8.json').read_text());r['costs']=json.loads((OUT/f'{name}_costs.json').read_text());r['label']=label;rows.append(r)
 assert len({r['manifest_sha256'] for r in rows})==1
 lines=['# SlimNeck 四组消融对比','',
 '四模型均重新完整验证 6003 张图片，batch=8、640×640、FP32、rect=False、conf=0.001、IoU=0.7。RTX 4060 Ti。每组独立进程、预热 30 批。',
 '检测耗时为验证器 CUDA 同步计时的预处理＋推理＋后处理，不含读图、指标计算、切片及跟踪；单次全量验证的均值不代表统计显著性。',
 '', '|模型|P %|R %|mAP50 %|mAP50–95 %|参数 M|GFLOPs|文件 MB|检测 ms/张|张/s|显存 MiB|',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  c=r['costs'];v=[100*r['metrics'][k] for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)')]+[c['parameters']/1e6,c['fused_gflops'],c['file_mb'],r['detector_ms_per_image'],r['detector_images_s'],r['allocated_peak_mib']]
  lines.append('|'+r['label']+'|'+'|'.join(f'{x:.3f}' for x in v)+'|')
 lines+=['','GFLOPs 按融合后结构、2 FLOPs/MAC 统计，部分函数式算子未完整计入。MobileNetV4 为清除未执行 layer5 的副本。显存为 PyTorch 峰值 allocated。',
 '', '## 最佳训练日志（与统一验证分开）','', '|模型|轮数|最佳轮次|P %|R %|mAP50 %|mAP50–95 %|','|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  c=r['costs'];b=c['best_training_row'];v=[100*float(b[k]) for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)')]
  lines.append('|'+r['label']+f"|{c['training_epochs']}|{b['epoch']}|"+'|'.join(f'{x:.3f}' for x in v)+'|')
 lines+=['','## 方法范围','',
 'YOLO26s＋SlimNeck 恢复原始主干及原始颈部/检测头通道宽度，替换颈部 4 个融合模块为 VoVGSCSP、2 个下采样为 GSConv；从头训练 200 轮。',
 'MobileNetV4 版本同时采用较窄的颈部/检测头宽度。因此四组可比较两种整体架构下 SlimNeck 的作用，但跨主干差异不是仅替换主干的严格单因素实验。不能把全部参数、速度或精度差异单独归因于 MobileNetV4 主干。',
 '新模型与现有 MobileNetV4＋SlimNeck 采用同样的数据、增强、SGD 初始学习率 0.01、batch16、200轮、seed0、AMP；原始 YOLO26s 日志 pretrained=True 仅为布尔配置，单凭该字段不能确认是否加载过外部预训练权重。']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (OUT/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print('ALL COMPLETE',flush=True)


if __name__=='__main__':main()
