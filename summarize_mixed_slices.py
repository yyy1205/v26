"""Write a readable experiment report and preserve pre-fallback diagnostics."""
import json
import sys
import cv2
from pathlib import Path
from types import SimpleNamespace
from mixed_slice.core import read, save, grid, digest
from mixed_slice.workflow import draw_problems, draw_layout


def write_report(directory):
    out=Path(directory);manifest=read(out/'manifest.json');v=read(out/'validation.json')
    layout=read(out/'layout.json');width,height=manifest['video_size']
    lines=['# 混合切片实测报告','',
           '所有指标相对 reference_640，不是相对人工标注的精度。', '',
           '| 方案 | 窗口数 | 保留率 | 定位达标保留率 | 最差帧达标率 | 平均检测 ms/帧 | 质量通过 |',
           '|---|---:|---:|---:|---:|---:|---|']
    for name,s in v['schemes'].items():
        lines.append(f"| {name} | {s['windows']} | {s['retention']:.4%} | {s['qualified_retention']:.4%} | {s['worst_frame_qualified_retention']:.4%} | {s['mean_seconds']*1000:.2f} | {s['passes']} |")
    q=manifest['config']['quality']
    lines+=['',f"混合优化成功：{v['optimization_success']}；最终校准布局是否回退640：{layout['fallback_reference_640']}。",
            f"定位标准：中心误差≤{q['center_error_px']}像素、旋转IoU≥{q['quality_iou']}（初始阈值，非最优参数）。"]
    if q['center_error_px'] is None:
        lines[-1]=f"召回优先：不限制中心误差，同类别旋转IoU≥{q['match_iou']}计为保留；当前达标保留率与保留率相同。中心误差只报告，不参与通过判断。"
    lines+=['','| 方案 | 同类别未匹配 | 不限类别未匹配 | 几何匹配中的类别变化 |','|---|---:|---:|---:|']
    for name,s in v['schemes'].items():
        lines.append(f"| {name} | {s['reference_count']-s['matched']} | {s.get('class_agnostic_unmatched','NA')} | {s.get('class_change_count','NA')} |")
    log=out/'selection_log.jsonl'
    events=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    if layout['fallback_reference_640']:
        windows=grid(width,height,1280,manifest['config']['overlap'])
        for event in events:
            if event['action']=='accept' and event['window']['id'] not in {w['id'] for w in windows}:windows.append(event['window'])
        trial=out/'search_trials'/(digest(sorted(w['id'] for w in windows))+'.json')
        if trial.exists():
            data=read(trial);save(out/'search_attempt_before_fallback.json',{'windows':windows,**data})
            draw_problems(SimpleNamespace(width=width,height=height),data['reports'],out/'search_attempt_problems.png')
            cap=cv2.VideoCapture(manifest['config']['video'])
            cap.set(cv2.CAP_PROP_POS_FRAMES,layout['calibration_frames'][0]);ok,frame=cap.read();cap.release()
            if ok:draw_layout(None,windows,out/'search_attempt_layout.png',frame)
            lines+=['',f"回退前尝试布局：{len(windows)}窗口，校准定位达标保留率 {data['summary']['qualified_retention']:.4%}。",
                    '其未匹配/定位偏差位置保存在 search_attempt_problems.png 和 search_attempt_before_fallback.json。']
    if (out/'offline_cost.json').exists():
        cost=read(out/'offline_cost.json');lines+=['',f"累计已记录离线开销：{cost['total_seconds']:.2f}秒（校准和验证会话，含I/O）。"]
    lines+=['','测试范围：40/20为默认完整抽样实验；实际帧数见samples.json。完整视频是否跑完须看video_detections/state.json，不能由验证测速推断。',
            '固定960的验证结果仅作为预先指定的对照，不用于回调优化冻结布局。']
    if v.get('timing_scope'):
        lines+=['','本报告平均检测耗时只包含模型调用（含模型内部预处理/后处理）和OBB坐标映射/结果传回CPU；不含ROI处理、裁剪、全图融合、解码和保存。完整处理耗时另存validation_trials。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':write_report(sys.argv[1])
