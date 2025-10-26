from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import math
import cv2
import numpy as np

from .common import _ensure_dir


def _crop_percent(img: np.ndarray, pct: float) -> np.ndarray:
    h, w = img.shape[:2]
    dx = int(round(w * pct))
    dy = int(round(h * pct))
    return img[dy:h - dy, dx:w - dx]


def _standardize_then_crop10(img: np.ndarray) -> np.ndarray:
    H_STD, W_STD = 748, 744
    OUT_W, OUT_H = 608, 632
    h, w = img.shape[:2]
    if abs(w - W_STD) > 20 or abs(h - H_STD) > 20:
        interp = cv2.INTER_AREA if (w > W_STD or h > H_STD) else cv2.INTER_CUBIC
        img = cv2.resize(img, (W_STD, H_STD), interpolation=interp)
        h, w = img.shape[:2]
    left, right, top, bottom = 40, 96, 44, 72
    dW = w - W_STD
    dH = h - H_STD
    left += math.floor(dW / 2)
    right += math.ceil(dW / 2)
    top += math.floor(dH / 2)
    bottom += math.ceil(dH / 2)
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(w, w - right), min(h, h - bottom)
    cropped = img[y1:y2, x1:x2]
    if cropped.shape[1] != OUT_W or cropped.shape[0] != OUT_H:
        interp = cv2.INTER_AREA if (cropped.shape[1] > OUT_W or cropped.shape[0] > OUT_H) else cv2.INTER_CUBIC
        cropped = cv2.resize(cropped, (OUT_W, OUT_H), interpolation=interp)
    return _crop_percent(cropped, 0.10)


def prepare_clean_template_square(root: Path, map_label: str, logger=None, target_size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
    mapping = {
        'Default': '0_fixed.png',
        'Mountaintop': '1_fixed.png',
        'Crater': '2_fixed.png',
        'Rotted Woods': '3_fixed.png',
        'Noklateo': '5_fixed.png',
    }
    name = mapping.get(map_label or 'Default', '0_fixed.png')
    src = Path(root) / 'data' / 'maps' / name
    if not src.exists():
        return None
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    dx, dy = int(round(w * 0.10)), int(round(h * 0.10))
    tpl_cropped = img[dy:h - dy, dx:w - dx]
    if target_size is not None:
        tgt_w, tgt_h = target_size
        cur_h, cur_w = tpl_cropped.shape[:2]
        if cur_w != tgt_w or cur_h != tgt_h:
            interp = cv2.INTER_AREA if (tgt_w < cur_w or tgt_h < cur_h) else cv2.INTER_CUBIC
            tpl_cropped = cv2.resize(tpl_cropped, (tgt_w, tgt_h), interpolation=interp)
    cache_dir = Path(root) / 'data' / 'maps' / 'cache'
    _ensure_dir(cache_dir)
    cache_path = cache_dir / f"{name.replace('.png','')}_sq.npy"
    try:
        np.save(str(cache_path), tpl_cropped)
    except Exception:
        pass
    if logger:
        logger(f"[plan2] Prepared clean template: {cache_path.as_posix()}")
    return tpl_cropped


