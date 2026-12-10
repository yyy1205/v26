"""Create a separate no-layer5 checkpoint; verify original integrity and saved-copy outputs."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.tmp-ultralytics-config'))
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import torch_safe_load

SOURCE=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt'
OUT=ROOT/'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5'
DEST=OUT/'weights/best.pt'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flatten(obj):
    if isinstance(obj,torch.Tensor):
        yield obj
    elif isinstance(obj,dict):
        for value in obj.values():
            yield from flatten(value)
    elif isinstance(obj,(tuple,list)):
        for value in obj:
            yield from flatten(value)


def main():
    if DEST.exists():
        raise FileExistsError(f'Refusing to overwrite {DEST}')
    before_hash=digest(SOURCE)
    original_stat=SOURCE.stat()
    ckpt,_=torch_safe_load(str(SOURCE))
    removed={}
    for key in ('model','ema'):
        model=ckpt.get(key)
        if not isinstance(model,torch.nn.Module):
            continue
        backbone=model.model[0].backbone
        assert type(backbone).__name__=='MobileNetV4'
        removed[key]=sum(p.numel() for p in backbone.layer5.parameters())
        assert removed[key]==1356160
        backbone.layer5=torch.nn.Identity()
    assert removed
    ckpt['layer5_cleanup']=dict(source=str(SOURCE),source_sha256=before_hash,
        operation='Unused model.0.backbone.layer5 replaced by Identity; other weights unchanged.',
        note='Original architecture YAML still constructs layer5; use this serialized checkpoint for cleaned inference.')
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with DEST.open('xb') as f:
        torch.save(ckpt,f)
    del ckpt
    original=YOLO(str(SOURCE)).model.float().eval().cuda()
    cleaned=YOLO(str(DEST)).model.float().eval().cuda()
    source_state=original.state_dict()
    clean_state=cleaned.state_dict()
    expected={k:v for k,v in source_state.items() if not k.startswith('model.0.backbone.layer5.')}
    assert expected.keys()==clean_state.keys()
    assert all(torch.equal(v,clean_state[k]) for k,v in expected.items())
    source_params=sum(p.numel() for p in original.parameters())
    cleaned_params=sum(p.numel() for p in cleaned.parameters())
    checks=[]
    torch.manual_seed(20261125)
    with torch.inference_mode():
        for mode in ('unfused','standard_fused'):
            if mode=='standard_fused':
                original.fuse(verbose=False)
                cleaned.fuse(verbose=False)
            for size,batch in ((640,1),(960,1),(1280,1),(640,4)):
                x=torch.rand(batch,3,size,size,device='cuda')
                left=list(flatten(original(x)))
                right=list(flatten(cleaned(x)))
                assert len(left)==len(right)
                equal=all(torch.equal(u,v) for u,v in zip(left,right))
                checks.append(dict(mode=mode,size=size,batch=batch,tensors=len(left),exact_equal=equal))
                assert equal
    assert digest(SOURCE)==before_hash
    assert SOURCE.stat().st_mtime_ns==original_stat.st_mtime_ns
    report=dict(source=str(SOURCE),output=str(DEST),source_sha256=before_hash,
        output_sha256=digest(DEST),original_unchanged=True,remaining_state_exact_equal=True,
        source_parameters=source_params,cleaned_parameters=cleaned_params,removed_parameters=removed,
        source_bytes=original_stat.st_size,cleaned_bytes=DEST.stat().st_size,
        checks=checks,training_performed=False,
        notes=['No convolution/BN fusion saved; original precision and remaining weights preserved.',
               'P5 features and all three prediction scales remain unchanged.',
               'Forward FLOPs unchanged; file size and stored parameters reduced.',
               'Default training from YAML may recreate layer5; this artifact is a serialized cleaned model.'])
    (OUT/'cleanup_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text(
        '# 200轮轻量化模型：清理未执行的layer5\n\n'
        f'独立权重：`{DEST}`\n\n原始权重：`{SOURCE}`（SHA256与修改时间均确认未变化）。\n\n'
        f'参数量：{source_params:,} → {cleaned_params:,}。文件字节数：{original_stat.st_size:,} → {DEST.stat().st_size:,}。\n\n'
        '仅将未调用的layer5替换为Identity。未训练、未保存融合变换；P5特征及P3/P4/P5预测分支保留。\n\n'
        '重新加载后核验所有其余权重完全相同；融合前后分别使用640/960/1280单张与640批量4随机输入，返回张量完全一致。\n\n'
        '计算量不变；这是存储清理，不是新的通道剪枝或速度提升。默认训练器从原YAML重建网络时可能重新创建layer5。\n',encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
