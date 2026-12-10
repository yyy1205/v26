"""Six controlled postprocessing variants; no detector or tracker entry-point side effects."""
import copy
import numpy as np
from mixed_slice import fusion

VARIANTS = ("A_nms", "B_ios_conf", "C_ios_area", "D_truncation", "E_stitch", "F_full")


def ios_conf(dets, threshold=0.5):
    """Match the existing anchor-grouping rule, but retain the confidence anchor."""
    dets = sorted(copy.deepcopy(dets), key=lambda d: -d["conf"])
    polys = [fusion._to_poly(d["xywhr"]) for d in dets]
    used = set()
    result = []
    for i, det in enumerate(dets):
        if i in used:
            continue
        for j in range(i + 1, len(dets)):
            if j in used or dets[j]["cls"] != det["cls"]:
                continue
            area = min(polys[i].area, polys[j].area)
            if area > 0 and polys[i].intersection(polys[j]).area / area > threshold:
                used.add(j)
        result.append(det)
    return result


def apply(raw, variant, width, height):
    """Input already has common ROI and minimum-side filtering, at fixed detector confidence."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    fusion.frame_width, fusion.frame_height = width, height
    dets = copy.deepcopy(raw)
    for d in dets:
        d["xywhr"] = np.asarray(d["xywhr"], dtype=np.float32)
    counts = dict(input=len(dets), truncated=0, stitched_pairs=0, rejected=0)
    if variant in ("D_truncation", "E_stitch", "F_full"):
        dets = fusion._annotate_truncation(dets)
        counts["truncated"] = sum(d["_is_trunc"] for d in dets)
        stitched = []
        if variant in ("E_stitch", "F_full"):
            dets, stitched = fusion._stitch_fragments(dets)
            counts["stitched_pairs"] = len(stitched)
        retained = fusion._reject_fragments(dets)
        counts["rejected"] = len(dets) - len(retained)
        dets = retained + stitched
    if variant == "B_ios_conf":
        dets = ios_conf(dets)
    elif variant != "A_nms":
        dets = fusion._obb_nmm(dets, ios_thr=0.5,
                               truncation_aware=variant in ("D_truncation", "E_stitch", "F_full"))
    counts["after_grouping"] = len(dets)
    dets = fusion._rotated_nms(dets, iou_thr=0.2)
    counts["after_same_class_nms"] = len(dets)
    if variant == "F_full":
        dets = fusion._global_cross_class_nms(dets)
    counts["output"] = len(dets)
    return dets, counts
