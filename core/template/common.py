from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import yaml
import cv2


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if getattr(img, 'ndim', None) == 3 else img


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_yaml(path: Path) -> Dict:
    if not path.exists():
        return {}
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _build_scales(spec) -> List[float]:
    if isinstance(spec, dict):
        start = float(spec.get('start', 0.3))
        stop = float(spec.get('stop', 1.2))
        step = float(spec.get('step', 0.02))
        n = int(max(1, round((stop - start) / step) + 1))
        return [round(start + i * step, 6) for i in range(n)]
    if isinstance(spec, (list, tuple)):
        return [float(x) for x in spec]
    return [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


