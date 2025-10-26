from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, Tuple
import math
import cv2
import numpy as np

from .config import AppConfig
# 兼容处理：example.py 已移除时，提供降级占位实现
try:
    from .example import detect_map_frame_cfg  # type: ignore
except Exception:
    def detect_map_frame_cfg(root, img_bgr, logger=None):
        if logger:
            logger("[special] detect_map_frame_cfg fallback: example.py missing -> return None")
        return None, None


def _crop_10_percent(img: np.ndarray) -> np.ndarray:
    """对输入图像四周各裁剪10%，用于统一视野范围。"""
    h, w = img.shape[:2]
    top, bottom = int(h * 0.1), int(h * 0.9)
    left, right = int(w * 0.1), int(w * 0.9)
    return img[top:bottom, left:right]


def _standardize_608x632(frame_bgr: np.ndarray) -> np.ndarray:
    """将矩形 frame 对齐到 744x748 并按规则裁到 608x632，然后四周各裁 10%。

    规则（W,H 为输入尺寸）：
    - 若 |W-744|>20 或 |H-748|>20，先缩放为 744x748。
    - 基准裁剪：left=40, right=96, top=44, bottom=72。
    - 差异均分：dW=W-744，dH=H-748；left += floor(dW/2)，right += ceil(dW/2)；
      top += floor(dH/2)，bottom += ceil(dH/2)。
    - 裁后恒等：(W-left-right)=608，(H-top-bottom)=632。
    - 最后在 608x632 上再裁 10%。
    """
    H_STD, W_STD = 748, 744
    OUT_W, OUT_H = 608, 632

    h, w = frame_bgr.shape[:2]
    if abs(w - W_STD) > 20 or abs(h - H_STD) > 20:
        frame_bgr = cv2.resize(frame_bgr, (W_STD, H_STD), interpolation=cv2.INTER_AREA)
        h, w = frame_bgr.shape[:2]

    # 基准裁剪 + 差异均分
    left, right, top, bottom = 40, 96, 44, 72
    dW = w - W_STD
    dH = h - H_STD
    left += math.floor(dW / 2)
    right += math.ceil(dW / 2)
    top += math.floor(dH / 2)
    bottom += math.ceil(dH / 2)

    x1 = max(0, left)
    y1 = max(0, top)
    x2 = min(w, w - right)
    y2 = min(h, h - bottom)
    cropped = frame_bgr[y1:y2, x1:x2]
    # 保障尺寸正确（必要时再缩放到精确目标）
    if cropped.shape[1] != OUT_W or cropped.shape[0] != OUT_H:
        cropped = cv2.resize(cropped, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    return _crop_10_percent(cropped)


def _extract_regions(img: np.ndarray) -> Dict[str, np.ndarray]:
    """从裁10%后的图像中切出 4 个 25% 区域。
    - snow: 左上 25%
    - volcano: 上中 25%
    - rot: 右下 25%
    - hidden: 左下 25%
    """
    h, w = img.shape[:2]
    x_quarter = w // 4
    y_quarter = h // 4

    def rc(x0q: int, y0q: int, wq: int = 2, hq: int = 2) -> Tuple[int, int, int, int]:
        x0 = x0q * x_quarter
        y0 = y0q * y_quarter
        x1 = x0 + wq * x_quarter
        y1 = y0 + hq * y_quarter
        return x0, y0, x1, y1

    # 左上 2x2 quarter（25%）
    sx0, sy0, sx1, sy1 = rc(0, 0)
    # 上中 2x2 quarter：x 从 1/4 到 3/4，y 从 0 到 1/2
    vx0, vy0, vx1, vy1 = rc(1, 0)
    # 右下 2x2 quarter：x 从 1/2 到 1，y 从 1/2 到 1
    rx0, ry0, rx1, ry1 = rc(2, 2)
    # 左下 2x2 quarter：x 从 0 到 1/2，y 从 1/2 到 1
    hx0, hy0, hx1, hy1 = rc(0, 2)

    regions = {
        'snow': img[sy0:sy1, sx0:sx1],
        'volcano': img[vy0:vy1, vx0:vx1],
        'rot': img[ry0:ry1, rx0:rx1],
        'hidden': img[hy0:hy1, hx0:hx1],
    }
    return regions


def _hsv_hist(img_bgr: np.ndarray, bins_h: int, bins_s: int) -> np.ndarray:
    """计算 HSV(H,S) 2D 直方图并归一化。返回扁平化向量。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins_h, bins_s], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten()


def _bhatta_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    """Bhattacharyya 距离，越小越相似。"""
    # OpenCV compareHist 的实现可直接用于矩阵；此处手写以便对扁平化向量通用。
    h1 = h1.astype(np.float32)
    h2 = h2.astype(np.float32)
    h1 /= (np.sum(h1) + 1e-8)
    h2 /= (np.sum(h2) + 1e-8)
    coeff = np.sum(np.sqrt(h1 * h2))
    return float(np.sqrt(max(1e-8, 1.0 - coeff)))


def _load_or_build_template_hist(root: Path, name: str, bins_h: int, bins_s: int, cache_dir: Path) -> np.ndarray | None:
    """加载或生成模板直方图缓存（.npy）。模板文件固定为 data/maps/{base_cropped_X|cropped_X}.png。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}_h{bins_h}_s{bins_s}.npy"
    if cache_path.exists():
        try:
            return np.load(str(cache_path))
        except Exception:
            pass
    img_path = root / 'data' / 'maps' / f'{name}.png'
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    hist = _hsv_hist(img, bins_h, bins_s)
    try:
        np.save(str(cache_path), hist)
    except Exception:
        pass
    return hist


def judge_special_map_from_image(root: Path, image_path: Path, logger: Callable[[str], None] | None) -> Dict:
    """从原始截图中裁出 frame 并执行 plan2 判别，打印各区域分数与最终结论。

    返回字典包含：scores（逐区比较明细）与 final（结论）。
    """
    root = Path(root)
    cfg = AppConfig(root)
    cfg.load()
    bins_h, bins_s = tuple(cfg.get('special_hist_bins', [50, 60]) or [50, 60])
    margin = float(cfg.get('special_hist_margin', 0.02))
    sq_dir = cfg.get('special_square_output_dir', 'crops_square') or 'crops_square'
    save_sq = bool(cfg.get('special_save_square_crop', True))
    cache_dir = root / (cfg.get('special_template_cache_dir', 'data/maps/cache') or 'data/maps/cache')

    # 加载原图并检测 frame
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        if logger:
            logger("[special] Load image failed, skip special-map judge")
        return {'scores': [], 'final': None}

    rect_abs, rect_roi = detect_map_frame_cfg(root, img, logger)
    if rect_abs is None:
        if logger:
            logger("[special] No frame detected, skip special-map judge")
        return {'scores': [], 'final': None}

    x1, y1, x2, y2 = rect_abs
    frame = img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]

    # 标准化到 608x632 后四周裁 10%，并另存为“方形crops”
    square = _standardize_608x632(frame)
    if save_sq:
        try:
            out_dir = root / sq_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{Path(image_path).stem}_sq.png"
            cv2.imwrite(str(out_path), square)
            if logger:
                logger(f"[special] Square crop saved: {out_path.as_posix()}")
        except Exception as e:
            if logger:
                logger(f"[special] save square failed: {e}")
    else:
        if logger:
            logger("[special] Square crop saving disabled by config")

    regions = _extract_regions(square)

    # 预加载模板直方图
    template_map = {
        'snow': ('cropped_1', 'base_cropped_1'),
        'volcano': ('cropped_2', 'base_cropped_2'),
        'rot': ('cropped_3', 'base_cropped_3'),
        'hidden': ('cropped_5', 'base_cropped_5'),
    }
    special_to_label = {
        'snow': 'Mountaintop',
        'volcano': 'Crater',
        'rot': 'Rotted Woods',
        'hidden': 'Noklateo',
    }

    scores = []
    final = 'Default'
    for region_name, patch in regions.items():
        sp_name, base_name = template_map[region_name]
        h_sp = _load_or_build_template_hist(root, sp_name, bins_h, bins_s, cache_dir)
        h_base = _load_or_build_template_hist(root, base_name, bins_h, bins_s, cache_dir)
        if h_sp is None or h_base is None:
            if logger:
                logger(f"[special] Missing template for {region_name}, skip this region")
            continue
        h_real = _hsv_hist(patch, bins_h, bins_s)
        sc_sp = _bhatta_distance(h_real, h_sp)
        sc_base = _bhatta_distance(h_real, h_base)
        closer = 'base'
        if sc_sp + margin < sc_base:
            closer = f"special_{region_name}"
        elif sc_base + margin < sc_sp:
            closer = 'base'
        else:
            closer = 'uncertain'
        scores.append({'region': region_name, 'score_base': round(sc_base, 4), 'score_special': round(sc_sp, 4), 'closer': closer})

    # 单一验证原则：若存在某区明确更接近特殊模板，则直接判为该特殊地形
    for s in scores:
        if s['closer'].startswith('special_'):
            key = s['region']
            final = special_to_label.get(key, 'Default')
            break

    if logger:
        logger("[special] Region compare (Bhattacharyya, lower=closer):")
        for s in scores:
            logger(f"[special] - {s['region']}: base={s['score_base']}, special={s['score_special']} -> {s['closer']}")
        logger(f"[special] Final judgement: {final}")

    return {'scores': scores, 'final': final}


