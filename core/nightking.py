from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Optional
import hashlib
import json

import cv2
import numpy as np

from .config import AppConfig
# 兼容处理：example.py 已移除时，提供降级占位实现
try:
    from .example import detect_map_frame_cfg  # type: ignore
except Exception:
    def detect_map_frame_cfg(root, img_bgr, logger=None):
        if logger:
            logger("[nightking] detect_map_frame_cfg fallback: example.py missing -> return None")
        return None, None


_IDX_TO_NAME = {
    0: 'Gladius', 1: 'Adel', 2: 'Gnoster', 3: 'Maris',
    4: 'Libra', 5: 'Fulghor', 6: 'Caligo', 7: 'Heolstor', 8: 'Unknown',
}


def _sift_create(cfg: Dict[str, float] | None) -> Optional[cv2.SIFT]:
    try:
        if cfg is None:
            return cv2.SIFT_create()
        return cv2.SIFT_create(
            nfeatures=int(cfg.get('nfeatures', 0)),
            nOctaveLayers=int(cfg.get('nOctaveLayers', 3)),
            contrastThreshold=float(cfg.get('contrastThreshold', 0.04)),
            edgeThreshold=int(cfg.get('edgeThreshold', 10)),
            sigma=float(cfg.get('sigma', 1.6)),
        )
    except Exception:
        return None


def _orb_create() -> cv2.ORB:
    return cv2.ORB_create()


def _param_sig(alg: str, params: Dict[str, float]) -> str:
    s = json.dumps({'alg': alg, **params}, sort_keys=True)
    return hashlib.md5(s.encode('utf-8')).hexdigest()[:10]


def _load_or_build_template_features(root: Path,
                                     idx: int,
                                     use_sift: bool,
                                     sift_cfg: Dict[str, float],
                                     logger: Optional[Callable[[str], None]]) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    tpl_dir = root / 'data' / 'icons' / 'nightking'
    cache_dir = tpl_dir / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    tpl_path = tpl_dir / f'{idx}.png'
    img = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        if logger:
            logger(f"[nightking] missing template: {tpl_path.as_posix()}")
        return [], None

    kp: List[cv2.KeyPoint] = []
    des: Optional[np.ndarray] = None

    if use_sift:
        sig = _param_sig('sift', sift_cfg)
        cache_path = cache_dir / f'{idx}_sift_{sig}.npz'
        if cache_path.exists():
            try:
                data = np.load(str(cache_path))
                kp_xy = data['kp']  # Nx2
                des = data['des']
                kp = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kp_xy]
                return kp, des
            except Exception:
                pass
        sift = _sift_create(sift_cfg)
        if sift is None:
            return [], None
        kp, des = sift.detectAndCompute(img, None)
        try:
            kp_xy = np.array([[k.pt[0], k.pt[1]] for k in kp], dtype=np.float32)
            np.savez_compressed(str(cache_path), kp=kp_xy, des=des)
        except Exception:
            pass
        return kp, des
    else:
        orb = _orb_create()
        kp, des = orb.detectAndCompute(img, None)
        return kp, des


def _draw_keypoints(img_gray: np.ndarray, kp: List[cv2.KeyPoint]) -> np.ndarray:
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    return cv2.drawKeypoints(img_gray, kp, vis, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


def recognize_nightking_from_image(root: Path,
                                   image_path: Path,
                                   logger: Optional[Callable[[str], None]] = None,
                                   save_visuals: bool = True,
                                   pre_frame_bgr: Optional[np.ndarray] = None) -> Dict:
    """在截图上识别夜王：
    - 检测 frame，按 ROI 比例截取左下角 20%（可配置）。
    - SIFT（无则 ORB）特征匹配 + Ratio + 可选 Mutual + 可选 RANSAC。
    - 返回判定结果与明细，并输出可视化（可配置）。
    """
    root = Path(root)
    cfg = AppConfig(root)
    cfg.load()

    # ROI 比例与参数
    rx, ry, rw, rh = (cfg.get('nightking_roi_ratio', [0.0, 0.8, 0.2, 0.2]) or [0.0, 0.8, 0.2, 0.2])
    sift_params = cfg.get('nightking_sift', {
        'nfeatures': 0, 'nOctaveLayers': 3, 'contrastThreshold': 0.04, 'edgeThreshold': 10, 'sigma': 1.6,
    }) or {}
    match_params = cfg.get('nightking_match', {
        'knn_ratio': 0.75, 'use_mutual': True, 'use_ransac': True, 'ransac_reproj_thresh': 3.0,
    }) or {}
    thr = cfg.get('nightking_thresholds', {'accept': 0.30, 'margin': 0.02}) or {}
    accept_thr = float(thr.get('accept', 0.30))
    margin_thr = float(thr.get('margin', 0.02))
    # 评分权重（RANSAC 开启时）：final = alpha * inlier_ratio + beta * inlier_norm
    score_w = cfg.get('nightking_score_weights', {'alpha': 1.0, 'beta': 0.5}) or {}
    alpha = float(score_w.get('alpha', 1.0))
    beta = float(score_w.get('beta', 0.5))
    # 近似平手裁决（偏向 Unknown）
    tb = cfg.get('nightking_tiebreak', {'prefer_unknown': True, 'unknown_inlier_min': 12, 'epsilon': 0.03}) or {}
    prefer_unknown = bool(tb.get('prefer_unknown', True))
    unk_min_inlier = int(tb.get('unknown_inlier_min', 12))
    epsilon = float(tb.get('epsilon', 0.03))
    save_vis = bool(cfg.get('nightking_save_vis', True)) and bool(save_visuals)
    vis_dir = root / (cfg.get('nightking_vis_dir', 'outputs/nightking_vis') or 'outputs/nightking_vis')

    # 读图并检测 frame
    frame: Optional[np.ndarray] = None
    if pre_frame_bgr is not None:
        frame = pre_frame_bgr
    else:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            if logger:
                logger('[nightking] load image failed')
            return {'final': 'Unknown', 'score': 0.0, 'details': []}
        rect_abs, _ = detect_map_frame_cfg(root, img, logger, save_debug_override=bool(save_visuals))
        if rect_abs is None:
            if logger:
                logger('[nightking] no frame detected')
            return {'final': 'Unknown', 'score': 0.0, 'details': []}
        x1, y1, x2, y2 = rect_abs
        frame = img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]

    # ROI
    fh, fw = frame.shape[:2]
    x0 = int(float(rx) * fw)
    y0 = int(float(ry) * fh)
    x1r = int(min(fw, x0 + float(rw) * fw))
    y1r = int(min(fh, y0 + float(rh) * fh))
    roi = frame[y0:y1r, x0:x1r]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 轻量增强（可选）：对比度均衡
    try:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        roi_gray = clahe.apply(roi_gray)
    except Exception:
        pass

    # 算法选择
    sift = _sift_create(sift_params)
    use_sift = sift is not None
    if not use_sift and logger:
        logger('[nightking] SIFT unavailable -> fallback to ORB')

    # 提取 ROI 特征
    if use_sift:
        kp_roi, des_roi = sift.detectAndCompute(roi_gray, None)
        norm = cv2.NORM_L2
    else:
        orb = _orb_create()
        kp_roi, des_roi = orb.detectAndCompute(roi_gray, None)
        norm = cv2.NORM_HAMMING
    if des_roi is None or len(kp_roi) == 0:
        if logger:
            logger('[nightking] no features on roi')
        return {'final': 'Unknown', 'score': 0.0, 'details': []}

    # 关键点可视化
    if save_vis:
        try:
            if save_vis:
                vis_dir.mkdir(parents=True, exist_ok=True)
                roi_kp_img = _draw_keypoints(roi_gray, kp_roi)
                out_roi = vis_dir / f"{Path(image_path).stem}_roi.png"
                cv2.imwrite(str(out_roi), roi_kp_img)
                if logger:
                    logger(f"[nightking] ROI keypoints saved: {out_roi.as_posix()}")
        except Exception as e:
            if logger:
                logger(f"[nightking] save roi vis failed: {e}")

    # 匹配器
    bf = cv2.BFMatcher(norm)
    ratio = float(match_params.get('knn_ratio', 0.75))
    use_mutual = bool(match_params.get('use_mutual', True))
    use_ransac = bool(match_params.get('use_ransac', True))
    ransac_thr = float(match_params.get('ransac_reproj_thresh', 3.0))

    details: List[Dict] = []
    for idx in range(0, 9):
        kp_tpl, des_tpl = _load_or_build_template_features(root, idx, use_sift, sift_params, logger)
        if des_tpl is None or len(kp_tpl) == 0:
            details.append({'idx': idx, 'name': _IDX_TO_NAME.get(idx, str(idx)),
                            'kp_tpl': 0, 'kp_roi': int(len(kp_roi)),
                            'good': 0, 'inliers': 0,
                            'good_ratio': 0.0, 'inlier_ratio': 0.0, 'final_score': 0.0})
            continue

        # KNN Ratio
        good: List[cv2.DMatch] = []
        try:
            matches = bf.knnMatch(des_tpl, des_roi, k=2)  # tpl -> roi
            for m, n in matches:
                if m.distance < ratio * n.distance:
                    good.append(m)
        except Exception:
            good = []

        if use_mutual and len(good) > 0:
            mutual = []
            try:
                matches_rev = bf.knnMatch(des_roi, des_tpl, k=1)  # roi -> tpl
                rev_best = {m.queryIdx: m.trainIdx for m in [mr[0] for mr in matches_rev] if len(mr := [mr for mr in [mr] if True])}
            except Exception:
                rev_best = {}
            for m in good:
                # m: tpl.queryIdx -> roi.trainIdx
                ridx = m.trainIdx
                tidx = m.queryIdx
                if rev_best.get(ridx, None) == tidx:
                    mutual.append(m)
            good = mutual

        good_ratio = float(len(good)) / float(max(1, min(len(kp_tpl), len(kp_roi))))

        inliers = 0
        inlier_ratio = 0.0
        if use_ransac and len(good) >= 4:
            src = np.float32([kp_tpl[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_roi[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            try:
                _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thr)
                if mask is not None:
                    inliers = int(mask.sum())
                    inlier_ratio = float(inliers) / float(max(1, len(good)))
            except Exception:
                pass
        # 归一化绝对内点数（对称归一，削弱模板 kp 数优势）
        inlier_norm = float(inliers) / float(max(1, min(len(kp_tpl), len(kp_roi))))
        final_score = (alpha * inlier_ratio + beta * inlier_norm) if use_ransac else good_ratio
        details.append({
            'idx': idx,
            'name': _IDX_TO_NAME.get(idx, str(idx)),
            'kp_tpl': int(len(kp_tpl)),
            'kp_roi': int(len(kp_roi)),
            'good': int(len(good)),
            'inliers': int(inliers),
            'good_ratio': round(good_ratio, 4),
            'inlier_ratio': round(inlier_ratio, 4),
            'inlier_norm': round(inlier_norm, 4),
            'final_score': round(final_score, 4),
        })

    # 选取 Top1/Top2
    details_sorted = sorted(details, key=lambda d: d['final_score'], reverse=True)
    top1 = details_sorted[0] if details_sorted else {'idx': 8, 'name': 'Unknown', 'final_score': 0.0}
    top2 = details_sorted[1] if len(details_sorted) > 1 else {'idx': 8, 'name': 'Unknown', 'final_score': 0.0}

    final_name = 'Unknown'
    final_score = float(top1['final_score'])
    if final_score >= accept_thr and (final_score - float(top2['final_score'])) >= margin_thr:
        final_name = str(top1['name'])
    else:
        # 近似平手情况下，若 Unknown 内点数足够，则偏向 Unknown
        if prefer_unknown:
            unk = next((d for d in details_sorted if d['name'] == 'Unknown'), None)
            if unk is not None:
                if (float(top1['final_score']) - float(unk['final_score'])) <= epsilon and int(unk['inliers']) >= unk_min_inlier:
                    final_name = 'Unknown'

    # 日志输出
    if logger:
        logger(f"[nightking] ROI: x={x0}, y={y0}, w={x1r - x0}, h={y1r - y0}, alg={'SIFT' if use_sift else 'ORB'}, kp_roi={len(kp_roi)}")
        for d in details_sorted[:9]:
            logger(f"[nightking] {d['idx']}:{d['name']} kp_tpl={d['kp_tpl']} kp_roi={d['kp_roi']} good={d['good']} inliers={d['inliers']} gr={d['good_ratio']} ir={d['inlier_ratio']} in={d['inlier_norm']} score={d['final_score']}")
        logger(f"[nightking] Top1={top1['name']}({top1['final_score']}), Top2={top2['name']}({top2['final_score']}) -> Final={final_name} (thr={accept_thr}, margin={margin_thr})")

    return {
        'final': final_name,
        'score': final_score,
        'details': details_sorted,
    }


