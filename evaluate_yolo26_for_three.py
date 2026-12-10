"""Evaluate original YOLO26s with the same validation procedure as trained PConv."""
from pathlib import Path

if __name__=='__main__':
    source=Path('validate_dwconv_batch16.py').read_text(encoding='utf-8')
    source=source.replace('outputs/dwconv_revalidation_batch16','outputs/three_models_20261127/validation_yolo26')
    start=source.index('    runs=')
    end=source.index('    for name,path',start)
    source=source[:start]+"    runs={'yolo26s':'runs/obb/exp_yolo26s_baseline_200-2/weights/best.pt'}\n"+source[end:]
    source=source.replace('parameters_unfused=params,gflops_640_unfused=flops,',
        'parameters_unfused=params,gflops_640_unfused=flops,file_bytes=(ROOT/path).stat().st_size,')
    exec(compile(source,__file__,'exec'),{'__name__':'__main__'})
