"""Uniform full validation of four trained OBB detectors."""
from pathlib import Path

RUNS={
    'slimneck':'runs/obb/exp_mobilenetv4_slimneck_scratch200/weights/best.pt',
    'mobilenetv4':'runs/obb/exp_yolo26_mobilenetv4_200_no_layer5/weights/best.pt',
    'pconv':'runs/obb/exp_mobilenetv4_pconv_all4_scratch200/weights/best.pt',
    'yolo26s':'runs/obb/exp_yolo26s_baseline_200-2/weights/best.pt',
}

if __name__=='__main__':
    source=Path(__file__).with_name('validate_dwconv_batch16.py').read_text(encoding='utf-8')
    source=source.replace('outputs/dwconv_revalidation_batch16','outputs/slimneck_trained_20261130/validation')
    start=source.index('    runs=');end=source.index('    for name,path',start)
    source=source[:start]+'    runs='+repr(RUNS)+'\n'+source[end:]
    source=source.replace('parameters_unfused=params,gflops_640_unfused=flops,',
        'parameters_unfused=params,gflops_640_unfused=flops,file_bytes=(ROOT/path).stat().st_size,')
    source=source.replace('        warmup(model)', '''        if name=='slimneck':
            from train_slimneck_200 import inspect_structure
            inspect_structure(model.model)
        warmup(model)''')
    exec(compile(source,__file__,'exec'),{'__name__':'__main__'})
