from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from .common import _load_yaml


def get_mask_params(root: Path, map_label: str) -> Tuple[float, int]:
    cfg_plan2 = _load_yaml(Path(root) / 'config.plan2.yaml')
    masks = cfg_plan2.get('mask', {}) or {}
    params = masks.get(map_label) or masks.get('Default') or {}
    thr_factor = float(params.get('thr_factor', 0.8))
    expand_px = int(params.get('expand_px', 20))
    return thr_factor, expand_px


def build_diff_mask(square: np.ndarray, tpl_resized: np.ndarray, thr_factor: float, expand_px: int) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    real_gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    tpl_gray = cv2.cvtColor(tpl_resized, cv2.COLOR_BGR2GRAY)
    if tpl_gray.shape != real_gray.shape:
        interp = cv2.INTER_AREA if (tpl_gray.shape[1] > real_gray.shape[1] or tpl_gray.shape[0] > real_gray.shape[0]) else cv2.INTER_CUBIC
        tpl_gray = cv2.resize(tpl_gray, (real_gray.shape[1], real_gray.shape[0]), interpolation=interp)
    diff = cv2.absdiff(real_gray, tpl_gray).astype(np.float32)
    diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mean_val = float(np.mean(diff_norm)); std_val = float(np.std(diff_norm))
    thr = int(min(255, max(0, mean_val + float(thr_factor) * std_val)))
    _, mask = cv2.threshold(diff_norm, thr, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    k = max(1, int(expand_px))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask_final = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    cnts, _ = cv2.findContours(mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = [cv2.boundingRect(c) for c in cnts]
    return mask_final, rois


