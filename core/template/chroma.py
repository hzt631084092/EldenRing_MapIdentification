from __future__ import annotations
from typing import List, Tuple, Optional
import cv2
import numpy as np

from .nms import _nms_keep_indices


def _lab_ab_channels(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)
    return a, b


def _zscore_only(x: np.ndarray) -> np.ndarray:
    m = float(np.mean(x))
    sd = float(np.std(x)) + 1e-6
    return (x - m) / sd


def _rgb_chroma_norm_bgr(bgr: np.ndarray) -> np.ndarray:
    x = bgr.astype(np.float32)
    s = np.sum(x, axis=2, keepdims=True) + 1e-6
    return x / s


def _resize_for_scale(img: np.ndarray, s: float) -> Optional[np.ndarray]:
    th = int(round(img.shape[0] * s))
    tw = int(round(img.shape[1] * s))
    if th < 8 or tw < 8:
        return None
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)


def _multiscale_chroma_ab_initial(img_bgr: np.ndarray,
                                  tpl_bgr: np.ndarray,
                                  scales: List[float],
                                  thr: float,
                                  per_scale_topk: int,
                                  nms_iou: float,
                                  topk_initial: int,
                                  wa: float,
                                  wb: float) -> Tuple[List[List[int]], List[float], List[float]]:
    Ha, Wa = img_bgr.shape[:2]
    ia, ib = _lab_ab_channels(img_bgr)
    ta, tb = _lab_ab_channels(tpl_bgr)
    ta_z = _zscore_only(ta)
    tb_z = _zscore_only(tb)
    rects: List[List[int]] = []
    scores: List[float] = []
    scale_list: List[float] = []
    wsum = max(1e-6, float(wa + wb))
    wa = float(wa) / wsum
    wb = float(wb) / wsum
    for s in scales:
        tas = _resize_for_scale(ta_z, s)
        tbs = _resize_for_scale(tb_z, s)
        if tas is None or tbs is None:
            continue
        th, tw = tas.shape[:2]
        if th < 8 or tw < 8 or th >= Ha or tw >= Wa:
            continue
        ra = cv2.matchTemplate(ia, tas, cv2.TM_CCOEFF_NORMED)
        rb = cv2.matchTemplate(ib, tbs, cv2.TM_CCOEFF_NORMED)
        r = wa * ra + wb * rb
        ys, xs = np.where(r >= thr)
        if ys.size == 0:
            continue
        vals = r[ys, xs]
        order = np.argsort(vals)[::-1][:int(per_scale_topk)]
        sel_xs = xs[order]; sel_ys = ys[order]
        for y, x in zip(sel_ys, sel_xs):
            rects.append([int(x), int(y), int(tw), int(th)])
            scores.append(float(r[int(y), int(x)]))
            scale_list.append(float(s))
    if not rects:
        return [], [], []
    # 直接做 NMS 保持 topk（不再执行单通道去重）
    keep = _nms_keep_indices(rects, scores, float(nms_iou), int(topk_initial))
    rects = [rects[i] for i in keep]
    scores = [scores[i] for i in keep]
    scale_list = [scale_list[i] for i in keep]
    return rects, scores, scale_list


def _verify_rgb_chroma_scores(img_bgr: np.ndarray,
                              tpl_bgr: np.ndarray,
                              rects: List[List[int]],
                              scales: List[float],
                              roi_expand_px: int) -> List[float]:
    H, W = img_bgr.shape[:2]
    img_noz = _rgb_chroma_norm_bgr(img_bgr)
    scores: List[float] = []
    base_tpl_noz = _rgb_chroma_norm_bgr(tpl_bgr)
    for r, s in zip(rects, scales):
        x, y, w, h = r
        x0 = max(0, int(x) - int(roi_expand_px)); y0 = max(0, int(y) - int(roi_expand_px))
        x1 = min(W, int(x + w + roi_expand_px)); y1 = min(H, int(y + h + roi_expand_px))
        roi = img_noz[y0:y1, x0:x1, :]
        th = int(round(base_tpl_noz.shape[0] * s)); tw = int(round(base_tpl_noz.shape[1] * s))
        if th < 1 or tw < 1:
            scores.append(float(-1.0)); continue
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        tpl_noz = cv2.resize(base_tpl_noz, (tw, th), interpolation=interp)
        if roi.shape[0] < th or roi.shape[1] < tw:
            scores.append(float(-1.0)); continue
        res = cv2.matchTemplate(roi.astype(np.float32), tpl_noz.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        scores.append(float(cv2.minMaxLoc(res)[1]))
    return scores


