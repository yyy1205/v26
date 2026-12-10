# -*- coding: utf-8 -*-
"""Same 100-frame comparison with raw ROI detections; no application fusion/filtering."""
from pathlib import Path
import experiment_slicing_visualization as base
from mixed_slice.core import read, save

class RawROIEngine(base.Engine):
    def fuse(self, raw):
        # Intentionally bypass short-side gate, fragments, stitching, NMM, and all global suppression.
        return [d for d in raw if self.roi.contains(d)]

if __name__=='__main__':
    base.OUT=Path('outputs/slicing_no_fusion_20261204')
    base.Engine=RawROIEngine
    base.main()
    q=read(base.OUT/'protocol.json')
    q['application_postprocessing']='DISABLED: short-side filter, fragments, stitching, same/cross-class NMM, global NMS. Keep confidence threshold, model decoding, coordinate restoration and ROI center filtering. Duplicate boxes retained.'
    q['wrapper_script']=str(Path(__file__))
    save(base.OUT/'protocol.json',q)
    path=base.OUT/'REPORT.md'
    s=path.read_text(encoding='utf-8')
    s=s.replace('完整后处理','关闭应用层后处理（保留ROI与坐标还原）')
    s=s.replace('后处理对所有方案统一启用。边界恢复不能单独归因于切片或NMM，本实验不估计后处理模块独立收益。','所有方案均关闭短边过滤、碎片感知、拼接、NMM及全局抑制。重叠切片重复框未去重，按一对一评价计为FP，因此FP不全是背景误检。')
    s=s.replace('|whole|0.000|','|whole|—|')
    s+='\n\n与完整流程的精度对照可使用同一100帧结果；两次独立运行的耗时不能直接当作后处理模块精确耗时。\n'
    path.write_text(s,encoding='utf-8')
