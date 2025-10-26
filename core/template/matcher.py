from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math
import cv2
import numpy as np

from .common import _ensure_dir, _load_yaml, _build_scales, _to_gray
from .chroma import _multiscale_chroma_ab_initial, _verify_rgb_chroma_scores
from .nms import _nms_rectangles, _nms_keep_indices
from .visualize import visualize_icon_layers


def _sobel_mag_norm(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mmin, mmax = float(mag.min()), float(mag.max())
    if mmax > mmin:
        mag = (mag - mmin) / (mmax - mmin)
    else:
        mag = np.zeros_like(mag, dtype=np.float32)
    return mag


def _extract_subtemplate(gray: np.ndarray, left_frac: float, top_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape[:2]
    w_cut = int(round(w * float(left_frac)))
    h_cut = int(round(h * float(top_frac)))
    left = gray[:, :max(1, w_cut)]
    top = gray[:max(1, h_cut), :]
    return left, top


def _resize_for_scale(img: np.ndarray, s: float) -> Optional[np.ndarray]:
    th = int(round(img.shape[0] * s))
    tw = int(round(img.shape[1] * s))
    if th < 8 or tw < 8:
        return None
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)


def _rect_center(r: List[int]) -> Tuple[float, float]:
    return r[0] + r[2] / 2.0, r[1] + r[3] / 2.0


def _iou(a: List[int], b: List[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx); y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = aw * ah + bw * bh - inter
    return inter / (ua + 1e-9)


def _fuse_same_region(rects_A, scores_A, rects_B, scores_B, cfg_icon, final_topk_override: Optional[int] = None) -> Tuple[List[List[int]], List[float]]:
    tol = float(cfg_icon.get('fusion', {}).get('center_tol_px', 6))
    iou_min = float(cfg_icon.get('fusion', {}).get('iou_min', 0.15))
    rmin = float(cfg_icon.get('fusion', {}).get('size_ratio_min', 0.60))
    rmax = float(cfg_icon.get('fusion', {}).get('size_ratio_max', 1.60))
    pairs = []
    for ra, sa in zip(rects_A, scores_A):
        ca = _rect_center(ra)
        for rb, sb in zip(rects_B, scores_B):
            cb = _rect_center(rb)
            if (ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2 > tol * tol:
                continue
            if _iou(ra, rb) < iou_min:
                continue
            rw = ra[2] / float(rb[2] + 1e-9); rh = ra[3] / float(rb[3] + 1e-9)
            if not (rmin <= rw <= rmax and rmin <= rh <= rmax):
                continue
            fused = math.sqrt(max(0.0, sa) * max(0.0, sb))
            fx = int(round((ra[0] + rb[0]) / 2.0))
            fy = int(round((ra[1] + rb[1]) / 2.0))
            fw = int(round((ra[2] + rb[2]) / 2.0))
            fh = int(round((ra[3] + rb[3]) / 2.0))
            pairs.append(([fx, fy, fw, fh], fused))
    if not pairs:
        return [], []
    rects = [p[0] for p in pairs]
    scores = [p[1] for p in pairs]
    keep = _nms_rectangles(rects, scores, float(cfg_icon.get('nms', {}).get('iou', 0.35)))
    rects = [rects[i] for i in keep]
    scores = [scores[i] for i in keep]
    maxk = int(cfg_icon.get('nms', {}).get('final_topk', 8))
    if final_topk_override is not None:
        maxk = min(maxk, int(final_topk_override))
    order = np.argsort(scores)[::-1][:maxk]
    return [rects[i] for i in order], [scores[i] for i in order]


def _fuse_cross_region(rects_L, scores_L, rects_T, scores_T, cfg_icon, final_topk_override: Optional[int] = None) -> Tuple[List[List[int]], List[float]]:
    tol = float(cfg_icon.get('fusion', {}).get('topleft_tol_px', 4))
    iou_min = float(cfg_icon.get('fusion', {}).get('iou_min', 0.15))
    pairs = []
    for ra, sa in zip(rects_L, scores_L):
        for rb, sb in zip(rects_T, scores_T):
            if abs(ra[0] - rb[0]) > tol or abs(ra[1] - rb[1]) > tol:
                continue
            if _iou(ra, rb) < iou_min:
                continue
            fused = math.sqrt(max(0.0, sa) * max(0.0, sb))
            fx = int(round((ra[0] + rb[0]) / 2.0))
            fy = int(round((ra[1] + rb[1]) / 2.0))
            fw = int(round((ra[2] + rb[2]) / 2.0))
            fh = int(round((ra[3] + rb[3]) / 2.0))
            pairs.append(([fx, fy, fw, fh], fused))
    if not pairs:
        return [], []
    rects = [p[0] for p in pairs]
    scores = [p[1] for p in pairs]
    keep = _nms_rectangles(rects, scores, float(cfg_icon.get('nms', {}).get('iou', 0.35)))
    rects = [rects[i] for i in keep]
    scores = [scores[i] for i in keep]
    maxk = int(cfg_icon.get('nms', {}).get('final_topk', 8))
    if final_topk_override is not None:
        maxk = min(maxk, int(final_topk_override))
    order = np.argsort(scores)[::-1][:maxk]
    return [rects[i] for i in order], [scores[i] for i in order]


def match_icons_full_then_filter(root: Path,
                                 image_stem: str,
                                 square: np.ndarray,
                                 mask: np.ndarray,
                                 logger=None,
                                 make_visuals: bool = True) -> Dict[str, List[List[int]]]:
    cfg_plan2_path = Path(root) / 'config.plan2.yaml'
    cfg_plan2 = _load_yaml(cfg_plan2_path)
    icon_cfgs = cfg_plan2.get('icons', {})
    post_overlap = float(cfg_plan2.get('post_filter', {}).get('overlap_min_by_mask', 0.75))

    img_gray = _to_gray(square)
    try:
        img_gray_eq = cv2.equalizeHist(img_gray)
    except Exception:
        img_gray_eq = img_gray

    results: Dict[str, List[List[int]]] = {}
    for name, cfg_icon in icon_cfgs.items():
        sub = cfg_icon.get('subtemplates', {})
        left_frac = float(sub.get('left_frac', 1.0))
        top_frac = float(sub.get('top_frac', 1.0))
        mode = str(sub.get('mode', 'same')).lower()
        is_camp = (name == 'camp')
        is_cathedral = (name == 'cathedral')

        fam_map = {
            'fortress': 30,
            'camp': 32,
            'ruin': 34,
            'cathedral': 38,
            'mage_tower': 40,
            'flask': 41,
        }
        fam = fam_map.get(name)
        if fam is None:
            continue
        # 模板文件路径：flask 优先使用 41_fixed.png（若存在），否则回退 41.png
        if name == 'flask':
            fixed = Path(root) / 'data' / 'icons' / 'construct' / '41_fixed.png'
            plain = Path(root) / 'data' / 'icons' / 'construct' / '41.png'
            tpl_path = fixed if fixed.exists() else plain
        else:
            tpl_path = Path(root) / 'data' / 'icons' / 'construct' / f'{fam}.png'
        tpl_rgba = cv2.imread(str(tpl_path), cv2.IMREAD_UNCHANGED)
        if tpl_rgba is None:
            continue
        tpl_bgr = cv2.cvtColor(tpl_rgba, cv2.COLOR_BGRA2BGR) if (tpl_rgba.ndim == 3 and tpl_rgba.shape[2] == 4) else tpl_rgba
        tpl_gray = _to_gray(tpl_bgr)

        left_t, top_t = _extract_subtemplate(tpl_gray, left_frac, top_frac)

        bspec = cfg_icon.get('basic', {})
        espec = cfg_icon.get('edge', {})
        scales_b = _build_scales(bspec.get('scales', {}))
        scales_e = _build_scales(espec.get('scales', {}))
        thr_b = float(bspec.get('thr', 0.40))
        thr_e = float(espec.get('thr', 0.40))
        # Cathedral: 区分 A/B 通道阈值，若未配置则回退 thr_e
        thr_e_A = float(espec.get('thr_A', thr_e))
        thr_e_B = float(espec.get('thr_B', thr_e))
        blur_b = int(bspec.get('blur', 0))
        blur_sigma = float(espec.get('blur_sigma', 0.15))
        single_topk = int(cfg_icon.get('nms', {}).get('single_channel_topk', 12))
        per_scale_topk = int(cfg_icon.get('nms', {}).get('per_scale_topk', 16))

        # flask：Chroma 初验 + RGB 色度二验
        if name == 'flask':
            chroma_cfg = cfg_icon.get('chroma', {}) or {}
            weights = chroma_cfg.get('weights', {}) or {}
            wa = float(weights.get('a', 0.40)); wb = float(weights.get('b', 0.60))
            init_cfg = chroma_cfg.get('init', {}) or {}
            verify_cfg = chroma_cfg.get('verify', {}) or {}
            scales_init = _build_scales(init_cfg.get('scales', {}))
            thr_init = float(init_cfg.get('thr', 0.55))
            per_scale_k = int(cfg_icon.get('nms', {}).get('per_scale_topk', 16))
            nms_iou_init = float(cfg_icon.get('nms', {}).get('iou', 0.35))
            topk_initial = int(cfg_icon.get('nms', {}).get('single_channel_topk', 12))
            roi_expand = int(verify_cfg.get('roi_expand_px', 1))
            thr_verify = float(verify_cfg.get('thr', 0.40))

            rects_I, scores_I, scales_I = _multiscale_chroma_ab_initial(square, tpl_bgr, scales_init, thr_init, per_scale_k, nms_iou_init, topk_initial, wa, wb)
            scores_V = _verify_rgb_chroma_scores(square, tpl_bgr, rects_I, scales_I, roi_expand)
            kept: List[List[int]] = []
            for r, sv in zip(rects_I, scores_V):
                if float(sv) >= thr_verify:
                    kept.append(r)
            results[name] = kept
            if logger:
                logger(f"[plan2] icon={name}, init_top={len(rects_I)}, verify_kept={len(kept)}")
            if make_visuals:
                try:
                    rects_pass = [rects_I[i] for i, sv in enumerate(scores_V) if float(sv) >= thr_verify]
                    rects_fail = [rects_I[i] for i, sv in enumerate(scores_V) if float(sv) < thr_verify]
                    scores_pass = [sv for sv in scores_V if float(sv) >= thr_verify]
                    visualize_icon_layers(root, image_stem, name, square, rects_I, rects_pass, rects_fail, scores_I, scores_pass)
                except Exception:
                    pass
            continue

        # 通道A：camp 与 cathedral 均使用“边缘 NCC”+左子模板；否则为默认 Basic
        tpl_b = left_t if mode == 'cross' else (left_t if bool(bspec.get('use_left_when_same', False)) else tpl_gray)
        rects_A: List[List[int]] = []
        scores_A: List[float] = []
        H, W = img_gray.shape[:2]
        if is_camp or is_cathedral:
            I = _sobel_mag_norm(img_gray_eq)
            T = left_t  # 明确左子模板
            if blur_sigma and blur_sigma > 0:
                T = cv2.GaussianBlur(T, (3, 3), blur_sigma)
            T = _sobel_mag_norm(T)
            for s in scales_e:
                rs = _resize_for_scale(T, s)
                if rs is None:
                    continue
                th, tw = rs.shape[:2]
                if th >= H or tw >= W:
                    continue
                res = cv2.matchTemplate(I, rs, cv2.TM_CCOEFF_NORMED)
                thrA = thr_e_A if is_cathedral else thr_e
                ys, xs = np.where(res >= thrA)
                if ys.size == 0:
                    continue
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1][:per_scale_topk]
                sel_xs = xs[order]; sel_ys = ys[order]
                for y, x in zip(sel_ys, sel_xs):
                    rects_A.append([int(x), int(y), int(tw), int(th)])
                    scores_A.append(float(res[int(y), int(x)]))
        else:
            if blur_b in (3, 5):
                tpl_b = cv2.GaussianBlur(tpl_b, (blur_b, blur_b), 0)
            for s in scales_b:
                rs = _resize_for_scale(tpl_b, s)
                if rs is None:
                    continue
                th, tw = rs.shape[:2]
                if th >= H or tw >= W:
                    continue
                res = cv2.matchTemplate(img_gray, rs, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_b)
                if ys.size == 0:
                    continue
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1][:per_scale_topk]
                sel_xs = xs[order]; sel_ys = ys[order]
                for y, x in zip(sel_ys, sel_xs):
                    rects_A.append([int(x), int(y), int(tw), int(th)])
                    scores_A.append(float(res[int(y), int(x)]))
        if rects_A:
            keepA = _nms_keep_indices(rects_A, scores_A, float(cfg_icon.get('nms', {}).get('iou', 0.35)), 9999)
            rects_A = [rects_A[i] for i in keepA]
            scores_A = [scores_A[i] for i in keepA]
            order = np.argsort(scores_A)[::-1][:single_topk]
            rects_A = [rects_A[i] for i in order]
            scores_A = [scores_A[i] for i in order]

        # Edge 全图（B 通道）：camp 与 cathedral 使用上子模板；其他保留现有逻辑
        tpl_e = top_t if mode == 'cross' else (left_t if bool(espec.get('use_left_when_same', True)) else tpl_gray)
        rects_B: List[List[int]] = []
        scores_B: List[float] = []
        if is_camp:
            # camp 的 B 通道也使用“边缘 NCC”，但模板取上侧子模板
            I = _sobel_mag_norm(img_gray_eq)
            T = top_t
            if blur_sigma and blur_sigma > 0:
                T = cv2.GaussianBlur(T, (3, 3), blur_sigma)
            T = _sobel_mag_norm(T)
            for s in scales_e:
                rs = _resize_for_scale(T, s)
                if rs is None:
                    continue
                th, tw = rs.shape[:2]
                if th >= H or tw >= W:
                    continue
                res = cv2.matchTemplate(I, rs, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_e)
                if ys.size == 0:
                    continue
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1][:per_scale_topk]
                sel_xs = xs[order]; sel_ys = ys[order]
                for y, x in zip(sel_ys, sel_xs):
                    rects_B.append([int(x), int(y), int(tw), int(th)])
                    scores_B.append(float(res[int(y), int(x)]))
        elif is_cathedral:
            # cathedral 的 B 通道使用边缘 NCC + 上子模板 + 专用阈值
            I = _sobel_mag_norm(img_gray_eq)
            T = top_t
            if blur_sigma and blur_sigma > 0:
                T = cv2.GaussianBlur(T, (3, 3), blur_sigma)
            T = _sobel_mag_norm(T)
            for s in scales_e:
                rs = _resize_for_scale(T, s)
                if rs is None:
                    continue
                th, tw = rs.shape[:2]
                if th >= H or tw >= W:
                    continue
                res = cv2.matchTemplate(I, rs, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_e_B)
                if ys.size == 0:
                    continue
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1][:per_scale_topk]
                sel_xs = xs[order]; sel_ys = ys[order]
                for y, x in zip(sel_ys, sel_xs):
                    rects_B.append([int(x), int(y), int(tw), int(th)])
                    scores_B.append(float(res[int(y), int(x)]))
        else:
            I = _sobel_mag_norm(img_gray_eq)
            T = tpl_e
            if blur_sigma and blur_sigma > 0:
                T = cv2.GaussianBlur(T, (3, 3), blur_sigma)
            T = _sobel_mag_norm(T)
            for s in scales_e:
                rs = _resize_for_scale(T, s)
                if rs is None:
                    continue
                th, tw = rs.shape[:2]
                if th >= H or tw >= W:
                    continue
                res = cv2.matchTemplate(I, rs, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_e)
                if ys.size == 0:
                    continue
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1][:per_scale_topk]
                sel_xs = xs[order]; sel_ys = ys[order]
                for y, x in zip(sel_ys, sel_xs):
                    rects_B.append([int(x), int(y), int(tw), int(th)])
                    scores_B.append(float(res[int(y), int(x)]))
        if rects_B:
            keepB = _nms_keep_indices(rects_B, scores_B, float(cfg_icon.get('nms', {}).get('iou', 0.35)), 9999)
            rects_B = [rects_B[i] for i in keepB]
            scores_B = [scores_B[i] for i in keepB]
            order = np.argsort(scores_B)[::-1][:single_topk]
            rects_B = [rects_B[i] for i in order]
            scores_B = [scores_B[i] for i in order]

        # 融合
        if mode == 'cross':
            rectsF, scoresF = _fuse_cross_region(rects_A, scores_A, rects_B, scores_B, cfg_icon, final_topk_override=12)
        else:
            rectsF, scoresF = _fuse_same_region(rects_A, scores_A, rects_B, scores_B, cfg_icon, final_topk_override=12)

        # 掩膜重叠过滤
        def _overlap_with_mask_ratio(mask: np.ndarray, rect: List[int]) -> float:
            x, y, w, h = rect
            H, W = mask.shape[:2]
            x0 = max(0, x); y0 = max(0, y)
            x1 = min(W, x + w); y1 = min(H, y + h)
            if x1 <= x0 or y1 <= y0:
                return 0.0
            sub = mask[y0:y1, x0:x1]
            return float(np.count_nonzero(sub)) / float(max(1, sub.size))

        kept: List[List[int]] = []
        for r, s in zip(rectsF, scoresF):
            if _overlap_with_mask_ratio(mask, r) >= post_overlap:
                kept.append(r)
        # 不再做最终 NMS：掩膜通过即为最终结果
        results[name] = kept
        if logger:
            logger(f"[plan2] icon={name}, A_top={len(rects_A)}, B_top={len(rects_B)}, fused_after_mask={len(kept)}")
        if make_visuals:
            try:
                visualize_icon_layers(root, image_stem, name, square, rects_A, rects_B, kept, scores_A, scores_B)
            except Exception:
                pass
    return results


