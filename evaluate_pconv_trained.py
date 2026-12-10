"""Full trained PConv vs cleaned MobileNetV4 validation; no training."""
from pathlib import Path

def main():
    # Reuse the previously verified full-validation procedure with new checkpoints.
    source = Path(__file__).with_name('validate_dwconv_batch16.py').read_text(encoding='utf-8')
    source = source.replace('outputs/dwconv_revalidation_batch16', 'outputs/pconv_trained_20261127/validation')
    source = source.replace("'dwconv':'runs/obb/exp_yolo26_mobilenetv4_dwdown/weights/best.pt'",
        "'pconv':'runs/obb/exp_mobilenetv4_pconv_all4_scratch200/weights/best.pt'")
    source = source.replace('runs/obb/exp_yolo26_mobilenetv4_200/weights/best.pt',
        'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt')
    source = source.replace('        warmup(model)', '''        from pconv_candidate_modules import FasterInnerBlock
        count=sum(isinstance(m,FasterInnerBlock) for m in model.model.modules())
        assert count==(8 if name=='pconv' else 0), (name,count)
        warmup(model)''')
    source = source.replace("parameters_unfused=params,gflops_640_unfused=flops,",
        "parameters_unfused=params,gflops_640_unfused=flops,file_bytes=(ROOT/path).stat().st_size,")
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), {'__name__':'__main__'})

if __name__=='__main__':
    main()
