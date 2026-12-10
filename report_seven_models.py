"""Build a readable report without mixing training logs with fresh validation."""
import json
from evaluate_seven_models import OUT,RUNS

LABELS=['YOLO26s','MobileNetV4','MobileNetV4 剪枝','MobileNetV4 剪枝＋微调',
        'SlimNeck','SlimNeck 剪枝','SlimNeck 剪枝＋微调']


def main():
    rows=[json.loads((OUT/f'{n}.json').read_text()) for n in RUNS]
    assert len({r['image_manifest_sha256'] for r in rows})==1
    assert len({r['speed_image_manifest_sha256'] for r in rows})==1
    assert all(r['validation_images']==6003 for r in rows)
    lines=['# 七模型统一评测','',
           '设备 RTX 4060 Ti 16GB；FP32；输入 640×640。所有权重均为已有模型，没有在评测时训练。',
           '精度：完整 6003 张验证图片，batch=64（以 settings.json 为准），rect=False、conf=0.001、IoU=0.7。P/R 为验证器选定工作点，未与训练日志混用。',
           '测速：相同 1024 张真实验证图片预先解码并缩放至 640×640，batch=16/32/64，各预热 30 批、测 3 轮。batch=16 为随后补测；各批次不是同时交错测量。逐模型独立进程、顺序测量，未随机交错模型顺序；轮间差异可见下表，微小速度差异不视为显著。',
           'predict 延迟包含预处理、前向、后处理及 Python 调用，不含读取解码、切片、跟踪。张/秒为图片吞吐量，不是原始大图或视频帧率。',
           '', '## 精度及模型规模','',
           '|模型|P %|R %|mAP50 %|mAP50–95 %|有效结构参数 M|融合后 GFLOPs|原权重 MB|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
    for label,r in zip(LABELS,rows):
        values=[r['metrics'][k]*100 for k in keys]+[r['parameters_active_unfused']/1e6,r['fused_gflops'],r['file_bytes']/1e6]
        lines.append('|'+label+'|'+'|'.join(f'{x:.3f}' for x in values)+'|')
    lines+=['','有效结构参数是在未融合模型中移除从不调用的 layer5 后统计；原文件没有修改。GFLOPs 为标准 fuse 后的完整前向，以 THOP 按 2 FLOPs/MAC 估计，部分函数式算子未完整计入。MB=10^6 字节，MiB=2^20 字节。',
            '', '|模型|原文件保存参数 M|未执行 layer5 参数 M|','|---|---:|---:|']
    for label,r in zip(LABELS,rows):
        lines.append(f"|{label}|{r['parameters_stored']/1e6:.3f}|{r['unused_parameters_removed_in_memory']/1e6:.3f}|")
    for batch in sorted(rows[0]['predict_speed'],key=int):
        lines+=['',f'## batch={batch} 实测速度','',
                '|模型|整批 ms|平均每张 ms|张/s|峰值 allocated MiB|三轮整批均值 ms|',
                '|---|---:|---:|---:|---:|---|']
        for label,r in zip(LABELS,rows):
            s=r['predict_speed'][batch]
            rounds='/'.join(f'{v:.2f}' for v in s['round_mean_batch_ms'])
            lines.append(f"|{label}|{s['mean_batch_ms']:.3f}|{s['mean_image_ms']:.3f}|{s['images_s']:.2f}|{s['peak_allocated_mib']:.1f}|{rounds}|")
    lines+=['','峰值显存为 PyTorch 已分配张量内存，不等于包含 CUDA 上下文和缓存的整进程显存，更不等于整机 RAM。reserved 数据见 JSON。',
            '', '## 分类别 AP50–95','', '|模型|car %|truck %|bus %|','|---|---:|---:|---:|']
    for label,r in zip(LABELS,rows):
        assert r['per_class']['indices']==[0,1,2]
        lines.append('|'+label+'|'+'|'.join(f'{v*100:.3f}' for v in r['per_class']['ap50_95'])+'|')
    lines+=['','## 精度约束','', '以本次 YOLO26s 的 mAP50–95 为基准，下降不超过 1 个百分点：','',
            '|模型|mAP50–95 下降（百分点）|满足阈值|','|---|---:|---|']
    base=rows[0]['metrics'][keys[-1]]
    for label,r in zip(LABELS,rows):
        delta=100*(base-r['metrics'][keys[-1]])
        lines.append(f"|{label}|{delta:.3f}|{'是' if delta<=1 else '否'}|")
    lines+=['','## 权重来源','']
    lines += [f"- {label}: `{r['weights']}`" for label,r in zip(LABELS,rows)]
    lines+=['','仅剪枝与剪枝＋微调采用相同的主干 UIB 通道剪枝结构。训练历史不同，不可将两者间差异全部解释成剪枝本身的收益。要分离额外训练的贡献，还需未剪枝模型同设置额外微调的对照组。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':main()
