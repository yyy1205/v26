"""Fusion snapshot from tracktworoi.py, 2026-11-18. No entry-point side effects.
Legacy algorithm retained, configurable thresholds and source-window provenance.
Single-process module; ProbIoU NMS is distinct from exact rotated IoU evaluation.
"""
import cv2
import numpy as np
NMM_IOS_THR = 0.5
CLASS_MEDIAN_LONG = {0: 72.5, 1: 90.6, 2: 192.0}
EDGE_MARGIN = 3
EDGE_CONF_PENALTY = 0.15
SIZE_RATIO_THR = 0.7
REJECT_CONF_THR_INTERNAL = 0.6
REJECT_CONF_THR_BORDER = 0.4
STITCH_IOS_MAX = 0.5
STITCH_ANGLE_TOL_DEG = 15
STITCH_PERP_OVERLAP_MIN = 0.6
STITCH_GAP_TOL_PX = 30
STITCH_SIZE_RATIO_LO = 0.7
STITCH_SIZE_RATIO_HI = 1.4
GLOBAL_NMS_IOS_THR = 0.5
OPPOSITE_EDGE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
def _touched_edges(xywhr, slice_box, margin=None):
    margin = EDGE_MARGIN if margin is None else margin
    x1, y1, x2, y2 = slice_box
    pts = cv2.boxPoints(((float(xywhr[0]), float(xywhr[1])), (float(xywhr[2]), float(xywhr[3])), float(np.rad2deg(xywhr[4]))))
    edges = set()
    if pts[:, 0].min() <= x1 + margin:
        edges.add("left")
    if pts[:, 0].max() >= x2 - margin:
        edges.add("right")
    if pts[:, 1].min() <= y1 + margin:
        edges.add("top")
    if pts[:, 1].max() >= y2 - margin:
        edges.add("bottom")
    return edges

def _classify_edges(slice_box, edges, margin=None):
    margin = EDGE_MARGIN if margin is None else margin
    x1, y1, x2, y2 = slice_box
    border, internal = set(), set()
    for e in edges:
        is_border = (
            (e == "left" and x1 <= margin) or
            (e == "right" and x2 >= frame_width - margin) or
            (e == "top" and y1 <= margin) or
            (e == "bottom" and y2 >= frame_height - margin)
        )
        (border if is_border else internal).add(e)
    return border, internal

def _truncation_penalty(d):
    edges = _touched_edges(d['xywhr'], d['slice'])
    border_edges, internal_edges = _classify_edges(d['slice'], edges)
    long_side = max(d['xywhr'][2], d['xywhr'][3])
    median = CLASS_MEDIAN_LONG.get(d['cls'], 80.0)
    size_ratio = long_side / median
    undersized = size_ratio < SIZE_RATIO_THR

    is_trunc_internal = bool(internal_edges) and undersized
    is_trunc_border = bool(border_edges) and not internal_edges and undersized
    is_trunc = is_trunc_internal or is_trunc_border

    d['_border_edges'], d['_internal_edges'] = border_edges, internal_edges
    return (EDGE_CONF_PENALTY if is_trunc else 0.0), bool(edges), size_ratio, is_trunc, is_trunc_internal

def _annotate_truncation(dets):
    out = []
    for d in dets:
        d = dict(d)
        pen, et, sr, is_trunc, is_trunc_internal = _truncation_penalty(d)
        d['_penalty'], d['_edge_touch'], d['_size_ratio'] = pen, et, sr
        d['_is_trunc'], d['_is_trunc_internal'] = is_trunc, is_trunc_internal
        out.append(d)
    return out

def _reject_fragments(dets):
    """截断碎片硬性丢弃：贴内部切线的（航拍无遮挡，必然不完整）用更严阈值；贴真实边界的用更宽松阈值。"""
    out = []
    for d in dets:
        if d['_is_trunc']:
            thr = REJECT_CONF_THR_INTERNAL if d['_is_trunc_internal'] else REJECT_CONF_THR_BORDER
            if (d['conf'] - d['_penalty']) < thr:
                continue
        out.append(d)
    return out

def _to_poly(xywhr):
    cx, cy, w, h, r = xywhr
    pts = cv2.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(np.rad2deg(r))))
    from shapely.geometry import Polygon
    return Polygon(pts)

def _merge_by_corner_union(xywhr1, xywhr2):
    pts1 = cv2.boxPoints(((float(xywhr1[0]), float(xywhr1[1])), (float(xywhr1[2]), float(xywhr1[3])), float(np.rad2deg(xywhr1[4]))))
    pts2 = cv2.boxPoints(((float(xywhr2[0]), float(xywhr2[1])), (float(xywhr2[2]), float(xywhr2[3])), float(np.rad2deg(xywhr2[4]))))
    all_pts = np.vstack([pts1, pts2]).astype(np.float32)
    (cx, cy), (w, h), r = cv2.minAreaRect(all_pts)
    return np.array([cx, cy, w, h, np.deg2rad(r)], dtype=np.float32)

def _find_seam_axis(det_i, det_j):
    for e_i in det_i['_internal_edges']:
        e_j_wanted = OPPOSITE_EDGE[e_i]
        if e_j_wanted not in det_j['_internal_edges']:
            continue
        if e_i in ("left", "right"):
            if e_i == "right" and det_j['xywhr'][0] > det_i['xywhr'][0]:
                return "x"
            if e_i == "left" and det_j['xywhr'][0] < det_i['xywhr'][0]:
                return "x"
        else:
            if e_i == "bottom" and det_j['xywhr'][1] > det_i['xywhr'][1]:
                return "y"
            if e_i == "top" and det_j['xywhr'][1] < det_i['xywhr'][1]:
                return "y"
    return None

def _perpendicular_overlap_ratio(pts_i, pts_j, axis):
    dim = 1 if axis == "x" else 0
    lo = max(pts_i[:, dim].min(), pts_j[:, dim].min())
    hi = min(pts_i[:, dim].max(), pts_j[:, dim].max())
    overlap = max(0.0, hi - lo)
    span = min(pts_i[:, dim].max() - pts_i[:, dim].min(), pts_j[:, dim].max() - pts_j[:, dim].min())
    return overlap / span if span > 0 else 0.0

def _split_gap(pts_i, pts_j, axis):
    dim = 0 if axis == "x" else 1
    i_lo, i_hi = pts_i[:, dim].min(), pts_i[:, dim].max()
    j_lo, j_hi = pts_j[:, dim].min(), pts_j[:, dim].max()
    if i_hi <= j_lo:
        return j_lo - i_hi
    if j_hi <= i_lo:
        return i_lo - j_hi
    return -min(i_hi - j_lo, j_hi - i_lo)

def _stitch_fragments(dets):
    n = len(dets)
    used = [False] * n
    stitched = []
    for i in range(n):
        if used[i] or not dets[i]['_internal_edges']:
            continue
        for j in range(i + 1, n):
            if used[j] or dets[j]['cls'] != dets[i]['cls'] or not dets[j]['_internal_edges']:
                continue
            axis = _find_seam_axis(dets[i], dets[j])
            if axis is None:
                continue
            angle_diff = abs(((dets[i]['xywhr'][4] - dets[j]['xywhr'][4] + np.pi) % (2 * np.pi)) - np.pi)
            if np.rad2deg(angle_diff) > STITCH_ANGLE_TOL_DEG:
                continue
            pts_i = cv2.boxPoints(((float(dets[i]['xywhr'][0]), float(dets[i]['xywhr'][1])),
                                    (float(dets[i]['xywhr'][2]), float(dets[i]['xywhr'][3])),
                                    float(np.rad2deg(dets[i]['xywhr'][4]))))
            pts_j = cv2.boxPoints(((float(dets[j]['xywhr'][0]), float(dets[j]['xywhr'][1])),
                                    (float(dets[j]['xywhr'][2]), float(dets[j]['xywhr'][3])),
                                    float(np.rad2deg(dets[j]['xywhr'][4]))))
            if _perpendicular_overlap_ratio(pts_i, pts_j, axis) < STITCH_PERP_OVERLAP_MIN:
                continue
            if abs(_split_gap(pts_i, pts_j, axis)) > STITCH_GAP_TOL_PX:
                continue
            merged_xywhr = _merge_by_corner_union(dets[i]['xywhr'], dets[j]['xywhr'])
            long_side = max(merged_xywhr[2], merged_xywhr[3])
            median = CLASS_MEDIAN_LONG.get(dets[i]['cls'], 80.0)
            ratio = long_side / median
            if not (STITCH_SIZE_RATIO_LO <= ratio <= STITCH_SIZE_RATIO_HI):
                continue
            used[i] = used[j] = True
            new_det = dict(dets[i])
            new_det['xywhr'] = merged_xywhr
            new_det['sources'] = sorted(set(dets[i].get('sources', []) + dets[j].get('sources', [])))
            new_det['conf'] = max(dets[i]['conf'], dets[j]['conf'])
            new_det['slice'] = (-1e9, -1e9, 1e9, 1e9)  # 拼接后视为完整框，不会再被误判成截断
            stitched.append(new_det)
            break
    remaining = [d for k, d in enumerate(dets) if not used[k]]
    return remaining, stitched

def _obb_nmm(dets, ios_thr=0.5, truncation_aware=False, class_agnostic=False):
    if not dets:
        return []
    dets = [dict(d) for d in dets]
    if truncation_aware:
        for d in dets:
            pen, et, sr, is_trunc, is_trunc_internal = _truncation_penalty(d)
            d['_penalty'], d['_edge_touch'], d['_size_ratio'] = pen, et, sr
            d['_is_trunc'], d['_is_trunc_internal'] = is_trunc, is_trunc_internal
        dets.sort(key=lambda d: -(d['conf'] - d['_penalty']))
    else:
        dets.sort(key=lambda d: -d['conf'])

    polys = [_to_poly(d['xywhr']) for d in dets]
    bounds = [p.bounds for p in polys]
    merged = [False] * len(dets)
    result = []

    for i in range(len(dets)):
        if merged[i]:
            continue
        cur_cls     = dets[i]['cls']
        anchor_poly = polys[i]
        group       = [i]   # 同一物体的重复候选组，用于之后挑"最完整"的框

        for j in range(i + 1, len(dets)):
            if merged[j] or (not class_agnostic and dets[j]['cls'] != cur_cls):
                continue
            # Exact broad-phase rejection; preserves the legacy merge decision.
            ax0, ay0, ax1, ay1 = bounds[i]
            bx0, by0, bx1, by1 = bounds[j]
            if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
                continue
            inter    = anchor_poly.intersection(polys[j]).area
            min_area = min(anchor_poly.area, polys[j].area)
            if min_area > 0 and inter / min_area > ios_thr:
                merged[j] = True   # 抑制重叠框，标记为组内成员
                group.append(j)

        # 组内保留面积最大（最完整）的框，而不是置信度最高的：
        # 车身被干扰（车道标线/箭头等）导致的碎片检测，置信度有时反而高于完整检测，
        # 单纯按置信度选锚点会让残缺框顶掉完整框（video2 GT283 id594 案例已实测验证）。
        best = max(group, key=lambda k: polys[k].area)
        result.append({
            'xywhr': dets[best]['xywhr'].copy(),
            'conf':  float(dets[best]['conf']),
            'cls':   cur_cls,
            'sources': sorted({s for k in group for s in dets[k].get('sources', [])}),
        })
    return result

def _rotated_nms(dets, iou_thr=0.2, class_agnostic=False):
    if not dets:
        return []
    from ultralytics.utils.metrics import batch_probiou
    import torch
    dets = sorted(dets, key=lambda d: -d['conf'])
    xywhr_arr = np.array([d['xywhr'] for d in dets], dtype=np.float32)
    t = torch.from_numpy(xywhr_arr)
    iou_mat = batch_probiou(t, t).numpy()
    suppressed = [False] * len(dets)
    keep = []
    for i, d in enumerate(dets):
        if suppressed[i]:
            continue
        keep.append(d)
        for j in range(i + 1, len(dets)):
            if suppressed[j] or (not class_agnostic and dets[j]['cls'] != d['cls']):
                continue
            if iou_mat[i, j] > iou_thr:
                suppressed[j] = True
    return keep

def _global_cross_class_nms(dets):
    return _obb_nmm(dets, ios_thr=GLOBAL_NMS_IOS_THR, truncation_aware=False, class_agnostic=True)

def _full_detection_pipeline(raw_dets, nms_iou_thr=0.2):
    """截断感知完整流程：标注截断 -> 拼接碎片对 -> 硬性丢弃低质量碎片
    -> NMM(截断感知，同类别) -> NMS(同类别) -> 全局NMS(跨类别)。
    """
    annotated = _annotate_truncation(raw_dets)
    remaining, stitched = _stitch_fragments(annotated)
    cleaned = _reject_fragments(remaining) + stitched
    merged = _obb_nmm(cleaned, ios_thr=NMM_IOS_THR, truncation_aware=True)
    nms_result = _rotated_nms(merged, iou_thr=nms_iou_thr)
    return _global_cross_class_nms(nms_result)
