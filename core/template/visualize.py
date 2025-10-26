from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from .common import _ensure_dir, _load_yaml


def _draw_rects(canvas: np.ndarray, rects: List[List[int]], color_bgr: Tuple[int, int, int]) -> None:
    for x, y, w, h in rects:
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), color_bgr, 2)


def _overlay_mask(base_img_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    color = np.zeros_like(base_img_rgb)
    color[..., 2] = 255
    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
    base = base_img_rgb.astype(np.float32)
    out = base * (1 - alpha * mask_3) + color * (alpha * mask_3)
    return out.astype(np.uint8)


def visualize_and_save(root: Path,
                       image_stem: str,
                       square: np.ndarray,
                       mask: np.ndarray,
                       detections: Dict[str, List[List[int]]],
                       logger=None):
    out_dir = Path(root) / 'outputs' / 'plan2_vis'
    _ensure_dir(out_dir)

    overlay = _overlay_mask(square, mask, alpha=0.45)
    p_mask = out_dir / f"{image_stem}_mask.png"
    cv2.imwrite(str(p_mask), overlay)

    cfg_plan2 = _load_yaml(Path(root) / 'config.plan2.yaml')
    colors = cfg_plan2.get('colors', {})
    canvas = square.copy()
    def col(name, default):
        v = colors.get(name, default)
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return (int(v[2]), int(v[1]), int(v[0]))
        return default
    for name, rects in detections.items():
        _draw_rects(canvas, rects, col(name, (0, 255, 255)))
    p_icon = out_dir / f"{image_stem}_icons.png"
    cv2.imwrite(str(p_icon), canvas)
    if logger:
        logger(f"[plan2] Saved mask: {p_mask.as_posix()} ; icons: {p_icon.as_posix()}")
    return p_mask, p_icon


def visualize_icon_layers(root: Path,
                          image_stem: str,
                          icon_name: str,
                          base_img: np.ndarray,
                          rects_A: List[List[int]],
                          rects_B: List[List[int]],
                          rects_F: List[List[int]],
                          scores_A: Optional[List[float]] = None,
                          scores_B: Optional[List[float]] = None) -> Path:
    out_dir = Path(root) / 'outputs' / 'plan2_vis' / icon_name
    _ensure_dir(out_dir)
    canvas = base_img.copy()
    _draw_rects(canvas, rects_A, (255, 0, 0))
    _draw_rects(canvas, rects_B, (0, 255, 0))
    _draw_rects(canvas, rects_F, (0, 0, 255))
    if scores_A is not None and len(scores_A) == len(rects_A):
        for idx, (r, s) in enumerate(zip(rects_A, scores_A), start=1):
            x, y, w, h = r
            cv2.putText(canvas, f"T{idx} {s:.3f}", (int(x), max(0, int(y) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
    if scores_B is not None and len(scores_B) == len(rects_B):
        for idx, (r, s) in enumerate(zip(rects_B, scores_B), start=1):
            x, y, w, h = r
            cv2.putText(canvas, f"T{idx} {s:.3f}", (int(x), int(y) + int(h) + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    p = out_dir / f"{image_stem}_{icon_name}_layers.png"
    cv2.imwrite(str(p), canvas)
    return p


