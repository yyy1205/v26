"""Aggregate current validation, repeated real-image timings and model costs."""
import csv
import json
from pathlib import Path
from copy import deepcopy
from profile_model_components import ROOT, torch, YOLO
from try_c3k2_ghost import costs, sha

OUT=ROOT/'outputs/pconv_trained_20261127'
RUNS={'mobilenetv4':ROOT/'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt',
      'pconv':ROOT/'runs/obb/exp_mobilenetv4_pconv_all4_scratch200/weights/best.pt'}

def main():
    torch.set_num_threads(4)
    details={}
    for name,path in RUNS.items():
        model=YOLO(str(path)).model.float().eval().cuda()
        details[name]={'sha256':sha(path),'file_bytes':path.stat().st_size,'unfused':costs(model)}
        model.fuse(verbose=False)
        details[name]['fused']=costs(model)
        del model
    val=json.loads((OUT/'validation/results.json').read_text())
    speeds={str(b):json.loads((OUT/f'batch{b}/speed.json').read_text()) for b in (1,16)}
    history={}
    for name,folder in [('mobilenetv4','exp_yolo26_mobilenetv4_200'),('pconv','exp_mobilenetv4_pconv_all4_scratch200')]:
        with (ROOT/'runs/obb'/folder/'results.csv').open() as f:
            rows=list(csv.DictReader(f))
        best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
        history[name]={'epochs':len(rows),'best_map_epoch':int(best['epoch']),
            'best_map50_95':float(best['metrics/mAP50-95(B)']),'training_hours':float(rows[-1]['time'])/3600}
    report=dict(costs=details,validation=val,speed=speeds,training=history)
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    byname={r['model']:r for r in val['results']}
    names=['mobilenetv4','pconv']
    lines=['# Trained PConv comparison','',
        'Both models trained for 200 epochs. Full validation: 6003 images, batch16, 640, FP32, rect=False.',
        'Baseline removes the unused layer5 only; its predictions were previously verified unchanged.',
        '','| Metric | MobileNetV4 | PConv |','|---|---:|---:|']
    for label,key in [('Precision (%)','metrics/precision(B)'),('Recall (%)','metrics/recall(B)'),('mAP50 (%)','metrics/mAP50(B)'),('mAP50-95 (%)','metrics/mAP50-95(B)')]:
        lines.append('| '+label+' | '+' | '.join(f"{byname[n]['metrics'][key]*100:.4f}" for n in names)+' |')
    for label,values in [('Stored parameters (M)',[details[n]['unfused']['parameters']/1e6 for n in names]),
        ('Fused GFLOPs (640)',[details[n]['fused']['gflops'] for n in names]),
        ('Checkpoint MB',[details[n]['file_bytes']/1e6 for n in names])]:
        lines.append('| '+label+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    for batch,s in speeds.items():
        r={x['model']:x for x in s['results']}
        for label,key in [('predict ms/image','mean_ms'),('throughput images/s','fps')]:
            lines.append(f'| Batch{batch} {label} | '+ ' | '.join(f"{r[n][key]:.3f}" for n in ('original','candidate'))+' |')
    lines+=['','| Class AP50-95 (%) | MobileNetV4 | PConv |','|---|---:|---:|']
    for i,label in enumerate(('car','truck','bus')):
        lines.append('| '+label+' | '+' | '.join(f"{byname[n]['per_class_map50_95'][i]*100:.4f}" for n in names)+' |')
    lines+=['','Speed: same 512 decoded real validation images, 3 interleaved rounds, 30 warmup batches, RTX4060Ti FP32.',
        'Predict timing includes preprocessing, network, postprocessing and Python; excludes image decoding, slicing and tracking.',
        'Batch16 throughput is not full-video FPS. THOP counts 2 FLOPs/MAC and omits some functional operations.',
        'Validation precision/recall use the validator operating point, not fixed confidence 0.3.',
        'Training CSV metrics use a different evaluation context; do not mix them with this fresh validation.',
        'One seed per architecture: small accuracy differences do not establish a statistically robust benefit.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    print(json.dumps(history))

if __name__=='__main__':main()
