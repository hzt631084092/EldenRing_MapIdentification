from __future__ import annotations
from typing import List
import numpy as np


def _nms_rectangles(rects: List[List[int]], scores: List[float], iou_thresh: float) -> List[int]:
    if not rects:
        return []
    rr = np.array(rects, dtype=float)
    x1 = rr[:, 0]; y1 = rr[:, 1]
    x2 = x1 + rr[:, 2]; y2 = y1 + rr[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0]); keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _nms_keep_indices(rects: List[List[int]], scores: List[float], iou_thr: float, max_keep: int) -> List[int]:
    if not rects:
        return []
    rr = np.array(rects, dtype=float)
    sc = np.array(scores, dtype=float)
    order = np.argsort(sc)[::-1]
    keep: List[int] = []
    x1 = rr[:, 0]; y1 = rr[:, 1]; x2 = rr[:, 0] + rr[:, 2]; y2 = rr[:, 1] + rr[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    while order.size > 0 and len(keep) < max_keep:
        i = int(order[0]); keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]
    return keep


def _dedup_by_center_iou_size(rects: List[List[int]],
                              scores: List[float],
                              center_tol_px: float,
                              iou_min: float,
                              size_ratio_min: float,
                              size_ratio_max: float) -> List[int]:
    if not rects:
        return []
    order = list(np.argsort(np.array(scores, dtype=float))[::-1])
    keep: List[int] = []
    centers = [(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0) for r in rects]
    for i in order:
        ri = rects[i]
        ci = centers[i]
        wi = max(1e-6, float(ri[2])); hi = max(1e-6, float(ri[3]))
        duplicate = False
        for k in keep:
            rk = rects[k]
            ck = centers[k]
            dx = ci[0] - ck[0]; dy = ci[1] - ck[1]
            center_ok = (dx * dx + dy * dy) <= float(center_tol_px) * float(center_tol_px)
            # IoU
            x1 = max(ri[0], rk[0]); y1 = max(ri[1], rk[1])
            x2 = min(ri[0] + ri[2], rk[0] + rk[2]); y2 = min(ri[1] + ri[3], rk[1] + rk[3])
            if x2 <= x1 or y2 <= y1:
                inter = 0.0
            else:
                inter = float((x2 - x1) * (y2 - y1))
            ua = float(ri[2] * ri[3] + rk[2] * rk[3]) - inter + 1e-9
            iou = inter / ua
            # 尺寸比（双向约束）
            rw = float(ri[2]) / float(rk[2] + 1e-9)
            rh = float(ri[3]) / float(rk[3] + 1e-9)
            ratio_ok = (size_ratio_min <= rw <= size_ratio_max) and (size_ratio_min <= rh <= size_ratio_max)
            if center_ok and (iou >= float(iou_min)) and ratio_ok:
                duplicate = True
                break
        if not duplicate:
            keep.append(i)
    return keep


