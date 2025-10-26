from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math
import cv2
import numpy as np

from .common import _ensure_dir, _load_yaml, _build_scales, _to_gray
from .nms import _nms_keep_indices, _nms_rectangles
from .chroma import _multiscale_chroma_ab_initial, _verify_rgb_chroma_scores


def export_full_image_logs(root: Path,
                           image_stem: str,
                           square: np.ndarray,
                           mask: np.ndarray,
                           logger=None) -> Path:
    cfg = _load_yaml(Path(root) / 'config.plan2.yaml')
    icon_cfgs = cfg.get('icons', {})
    post_overlap = float(cfg.get('post_filter', {}).get('overlap_min_by_mask', 0.75))
    out_dir = Path(root) / 'outputs' / 'test'
    _ensure_dir(out_dir)

    shot_rgb = square
    shot_gray = _to_gray(shot_rgb)
    try:
        shot_gray_eq = cv2.equalizeHist(shot_gray)
    except Exception:
        shot_gray_eq = shot_gray

    H, W = shot_gray.shape
    log_out: Dict[str, object] = {
        'image_size': {'W': int(W), 'H': int(H)},
        'icons': {}
    }

    fam_map = {
        'fortress': 30,
        'camp': 32,
        'ruin': 34,
        'cathedral': 38,
        'mage_tower': 40,
        'flask': 41,
    }

    for name, cfg_icon in icon_cfgs.items():
        fam = fam_map.get(name)
        if fam is None:
            continue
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

        sub = cfg_icon.get('subtemplates', {})
        left_frac = float(sub.get('left_frac', 1.0))
        top_frac = float(sub.get('top_frac', 1.0))
        mode = str(sub.get('mode', 'same')).lower()
        left_t = tpl_gray[:, :max(1, int(round(tpl_gray.shape[1] * left_frac)))]
        top_t = tpl_gray[:max(1, int(round(tpl_gray.shape[0] * top_frac))), :]

        bspec = cfg_icon.get('basic', {})
        espec = cfg_icon.get('edge', {})
        scales_b = _build_scales(bspec.get('scales', {}))
        scales_e = _build_scales(espec.get('scales', {}))
        thr_b = float(bspec.get('thr', 0.40))
        thr_e = float(espec.get('thr', 0.40))
        # Cathedral: 允许 A/B 通道阈值独立
        thr_e_A = float(espec.get('thr_A', thr_e))
        thr_e_B = float(espec.get('thr_B', thr_e))
        blur_b = int(bspec.get('blur', 0))
        blur_sigma = float(espec.get('blur_sigma', 0.15))
        per_scale_topk = int(cfg_icon.get('nms', {}).get('per_scale_topk', 16))
        nms_iou = float(cfg_icon.get('nms', {}).get('iou', 0.35))
        single_channel_topk = int(cfg_icon.get('nms', {}).get('single_channel_topk', 12))

        # Basic logs（camp 不导出 Basic）
        basic_final = []
        per_scale: List[Dict[str, object]] = []
        if name != 'camp':
            tpl_b = left_t if mode == 'cross' else (left_t if bool(bspec.get('use_left_when_same', False)) else tpl_gray)
            if blur_b in (3, 5):
                tpl_b = cv2.GaussianBlur(tpl_b, (blur_b, blur_b), 0)
            boxes_all: List[Tuple[int, int, int, int]] = []
            scores_all: List[float] = []
            for s in scales_b:
                ts_h = int(round(tpl_b.shape[0] * s)); ts_w = int(round(tpl_b.shape[1] * s))
                if ts_h < 8 or ts_w < 8 or ts_h > H or ts_w > W:
                    per_scale.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': 0})
                    continue
                t_scaled = cv2.resize(tpl_b, (ts_w, ts_h), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)
                res = cv2.matchTemplate(shot_gray, t_scaled, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_b)
                cnt = int(len(xs))
                per_scale.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': cnt})
                if cnt > 0:
                    vals = res[ys, xs]
                    idxs = np.argsort(vals)[::-1][:per_scale_topk]
                    for k in idxs:
                        vx, vy, vs = int(xs[k]), int(ys[k]), float(vals[k])
                        boxes_all.append((vx, vy, ts_w, ts_h))
                        scores_all.append(vs)
            if scores_all:
                keep = _nms_keep_indices([[x, y, w, h] for (x, y, w, h) in boxes_all], scores_all, 0.35, 12)
                basic_final = [{
                    'rank': i + 1,
                    'x': int(boxes_all[idx][0]), 'y': int(boxes_all[idx][1]),
                    'w': int(boxes_all[idx][2]), 'h': int(boxes_all[idx][3]),
                    'score': float(scores_all[idx])
                } for i, idx in enumerate(keep)]

        # Edge logs（对 cathedral 进行双通道 Edge NCC：A=左子模板，B=上子模板；其他图标保持原逻辑）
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

        def _edge_channel(sub_tpl: np.ndarray, thr_edge: float) -> Tuple[List[Tuple[int,int,int,int]], List[float], List[Dict[str, object]]]:
            T = sub_tpl
            if blur_sigma and blur_sigma > 0:
                T = cv2.GaussianBlur(T, (3, 3), blur_sigma)
            T_grad = _sobel_mag_norm(T)
            I_grad = _sobel_mag_norm(shot_gray_eq)
            boxes: List[Tuple[int, int, int, int]] = []
            scores: List[float] = []
            per_scale_list: List[Dict[str, object]] = []
            for s in scales_e:
                ts_h = int(round(T_grad.shape[0] * s)); ts_w = int(round(T_grad.shape[1] * s))
                if ts_h < 8 or ts_w < 8 or ts_h > H or ts_w > W:
                    per_scale_list.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': 0})
                    continue
                T_scaled = cv2.resize(T_grad, (ts_w, ts_h), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)
                res = cv2.matchTemplate(I_grad, T_scaled, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr_edge)
                cnt = int(len(xs))
                per_scale_list.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': cnt})
                if cnt > 0:
                    vals = res[ys, xs]
                    idxs = np.argsort(vals)[::-1][:per_scale_topk]
                    for k in idxs:
                        vx, vy, vs = int(xs[k]), int(ys[k]), float(vals[k])
                        boxes.append((vx, vy, ts_w, ts_h))
                        scores.append(vs)
            return boxes, scores, per_scale_list

        def _finalize_channel(boxes: List[Tuple[int,int,int,int]], scores: List[float]) -> Tuple[List[Dict[str, object]], List[List[int]], List[float]]:
            if not scores:
                return [], [], []
            keep = _nms_keep_indices([[x, y, w, h] for (x, y, w, h) in boxes], scores, nms_iou, 9999)
            rects = [[int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][2]), int(boxes[i][3])] for i in keep]
            scs = [float(scores[i]) for i in keep]
            order = np.argsort(scs)[::-1][:single_channel_topk]
            rects = [rects[i] for i in order]
            scs = [scs[i] for i in order]
            finals = [{
                'rank': i + 1,
                'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3],
                'score': float(scs[i])
            } for i, r in enumerate(rects)]
            return finals, rects, scs

        def _fuse_cross(rects_L: List[List[int]], scores_L: List[float],
                        rects_T: List[List[int]], scores_T: List[float],
                        cfg_icon_local: Dict[str, object]) -> Tuple[List[List[int]], List[float]]:
            tol = float(cfg_icon_local.get('fusion', {}).get('topleft_tol_px', 4))
            iou_min_f = float(cfg_icon_local.get('fusion', {}).get('iou_min', 0.15))
            pairs: List[Tuple[List[int], float]] = []
            for ra, sa in zip(rects_L, scores_L):
                for rb, sb in zip(rects_T, scores_T):
                    if abs(ra[0] - rb[0]) > tol or abs(ra[1] - rb[1]) > tol:
                        continue
                    # IoU
                    ax, ay, aw, ah = ra
                    bx, by, bw, bh = rb
                    x1 = max(ax, bx); y1 = max(ay, by)
                    x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
                    if x2 <= x1 or y2 <= y1:
                        iou = 0.0
                    else:
                        inter = float((x2 - x1) * (y2 - y1))
                        ua = float(aw * ah + bw * bh) - inter + 1e-9
                        iou = inter / ua
                    if iou < iou_min_f:
                        continue
                    fused = math.sqrt(max(0.0, sa) * max(0.0, sb))
                    fx = int(round((ra[0] + rb[0]) / 2.0))
                    fy = int(round((ra[1] + rb[1]) / 2.0))
                    fw = int(round((ra[2] + rb[2]) / 2.0))
                    fh = int(round((ra[3] + rb[3]) / 2.0))
                    pairs.append(([fx, fy, fw, fh], fused))
            if not pairs:
                return [], []
            rects_f = [p[0] for p in pairs]
            scores_f = [p[1] for p in pairs]
            keep_f = _nms_rectangles(rects_f, scores_f, nms_iou)
            rects_f = [rects_f[i] for i in keep_f]
            scores_f = [scores_f[i] for i in keep_f]
            maxk = int(cfg_icon_local.get('nms', {}).get('final_topk', 12))
            order_f = np.argsort(scores_f)[::-1][:maxk]
            return [rects_f[i] for i in order_f], [scores_f[i] for i in order_f]

        if name == 'cathedral':
            # A 通道：左子模板 + thr_A；B 通道：上子模板 + thr_B
            boxes_A, scores_A_raw, per_scale_e_A = _edge_channel(left_t, thr_e_A)
            finals_A, rects_A, scores_A = _finalize_channel(boxes_A, scores_A_raw)

            boxes_B, scores_B_raw, per_scale_e_B = _edge_channel(top_t, thr_e_B)
            finals_B, rects_B, scores_B = _finalize_channel(boxes_B, scores_B_raw)

            # 交叉融合（真实执行）
            rects_F, scores_F = _fuse_cross(rects_A, scores_A, rects_B, scores_B, cfg_icon)

            # 掩膜过滤
            def _overlap_with_mask_ratio(mask_arr, rect):
                x, y, w, h = rect
                H2, W2 = mask_arr.shape[:2]
                x0 = max(0, x); y0 = max(0, y)
                x1 = min(W2, x + w); y1 = min(H2, y + h)
                if x1 <= x0 or y1 <= y0:
                    return 0.0
                sub = mask[y0:y1, x0:x1]
                return float(np.count_nonzero(sub)) / float(max(1, sub.size))
            overlaps_F = [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'overlap': _overlap_with_mask_ratio(mask, r)} for r in rects_F]
            kept_rects = [rects_F[i] for i, mo in enumerate(overlaps_F) if float(mo['overlap']) >= post_overlap]

            log_out['icons'][name] = {
                'edge_A': {
                    'params': {
                        'blur_sigma_template': blur_sigma,
                        'threshold': thr_e_A,
                        'nms_iou': nms_iou,
                        'single_channel_topk': single_channel_topk,
                    },
                    'per_scale_counts': per_scale_e_A,
                    'num_candidates_before_nms': int(len(scores_A_raw)),
                    'num_final_after_nms': int(len(finals_A)),
                    'final_detections': finals_A,
                },
                'edge_B': {
                    'params': {
                        'blur_sigma_template': blur_sigma,
                        'threshold': thr_e_B,
                        'nms_iou': nms_iou,
                        'single_channel_topk': single_channel_topk,
                    },
                    'per_scale_counts': per_scale_e_B,
                    'num_candidates_before_nms': int(len(scores_B_raw)),
                    'num_final_after_nms': int(len(finals_B)),
                    'final_detections': finals_B,
                },
                'fuse': {
                    'mode': 'cross',
                    'topleft_tol_px': float(cfg_icon.get('fusion', {}).get('topleft_tol_px', 4)),
                    'iou_min': float(cfg_icon.get('fusion', {}).get('iou_min', 0.15)),
                    'fused_before_mask': [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'score': float(s)} for r, s in zip(rects_F, scores_F)],
                },
                'mask_filter': {
                    'overlap_min': post_overlap,
                    'overlaps': overlaps_F,
                    'final_after_mask': [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3]} for r in kept_rects],
                }
            }
            continue

        # 非 cathedral：沿用原有 Edge 记录逻辑
        tpl_e = top_t if mode == 'cross' else (left_t if bool(espec.get('use_left_when_same', True)) else tpl_gray)
        if blur_sigma and blur_sigma > 0:
            tpl_e_blur = cv2.GaussianBlur(tpl_e, (3, 3), blur_sigma)
        else:
            tpl_e_blur = tpl_e
        T_grad = _sobel_mag_norm(tpl_e_blur)
        I_grad = _sobel_mag_norm(shot_gray_eq)
        boxes_e: List[Tuple[int, int, int, int]] = []
        scores_e: List[float] = []
        per_scale_e: List[Dict[str, object]] = []
        for s in scales_e:
            ts_h = int(round(T_grad.shape[0] * s)); ts_w = int(round(T_grad.shape[1] * s))
            if ts_h < 8 or ts_w < 8 or ts_h > H or ts_w > W:
                per_scale_e.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': 0})
                continue
            T_scaled = cv2.resize(T_grad, (ts_w, ts_h), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)
            res = cv2.matchTemplate(I_grad, T_scaled, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= thr_e)
            cnt = int(len(xs))
            per_scale_e.append({'scale': float(s), 'tpl_w': ts_w, 'tpl_h': ts_h, 'candidates': cnt})
            if cnt > 0:
                vals = res[ys, xs]
                idxs = np.argsort(vals)[::-1][:per_scale_topk]
                for k in idxs:
                    vx, vy, vs = int(xs[k]), int(ys[k]), float(vals[k])
                    boxes_e.append((vx, vy, ts_w, ts_h))
                    scores_e.append(vs)
        if scores_e:
            keep_e = _nms_keep_indices([[x, y, w, h] for (x, y, w, h) in boxes_e], scores_e, 0.35, 12)
            edge_final = [{
                'rank': i + 1,
                'x': int(boxes_e[idx][0]), 'y': int(boxes_e[idx][1]),
                'w': int(boxes_e[idx][2]), 'h': int(boxes_e[idx][3]),
                'score': float(scores_e[idx])
            } for i, idx in enumerate(keep_e)]
        else:
            edge_final = []

        # 交叉验证与掩膜过滤日志（简化输出）
        rects_A = [[d['x'], d['y'], d['w'], d['h']] for d in basic_final]
        scores_A = [float(d['score']) for d in basic_final]
        rects_B = [[d['x'], d['y'], d['w'], d['h']] for d in edge_final]
        scores_B = [float(d['score']) for d in edge_final]
        fused_rects = rects_A + rects_B
        fused_scores = scores_A + scores_B
        # 掩膜过滤：对齐识别流程
        def _overlap_with_mask_ratio(mask_arr, rect):
            x, y, w, h = rect
            H2, W2 = mask_arr.shape[:2]
            x0 = max(0, x); y0 = max(0, y)
            x1 = min(W2, x + w); y1 = min(H2, y + h)
            if x1 <= x0 or y1 <= y0:
                return 0.0
            sub = mask[y0:y1, x0:x1]
            return float(np.count_nonzero(sub)) / float(max(1, sub.size))
        mask_overlaps = [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'overlap': _overlap_with_mask_ratio(mask, r)} for r in fused_rects]
        kept_rects = [fused_rects[i] for i, mo in enumerate(mask_overlaps) if float(mo['overlap']) >= post_overlap]
        kept_scores = [fused_scores[i] for i, mo in enumerate(mask_overlaps) if float(mo['overlap']) >= post_overlap]
        kept_after_mask = [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'score': float(kept_scores[i])} for i, r in enumerate(kept_rects)]
        # 不再做最终 NMS：掩膜通过即为最终结果
        final_after_mask_nms = [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3]} for r in kept_rects]

        log_out['icons'][name] = {
            'basic': {
                'params': {
                    'blur_image': 0,
                    'blur_template': blur_b,
                    'threshold': thr_b,
                    'nms_iou': 0.35,
                    'final_topk': 12
                },
                'per_scale_counts': per_scale,
                'num_candidates_before_nms': int(len(scores_all)),
                'num_final_after_nms': int(len(basic_final)),
                'final_detections': basic_final,
            },
            'edge': {
                'params': {
                    'blur_sigma_template': blur_sigma,
                    'threshold': thr_e,
                    'nms_iou': 0.35,
                    'final_topk': 12
                },
                'per_scale_counts': per_scale_e,
                'num_candidates_before_nms': int(len(scores_e)),
                'num_final_after_nms': int(len(edge_final)),
                'final_detections': edge_final,
            },
            'cross_validate': {
                'mode': mode,
                'fused_before_mask': [{'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'score': float(s)} for r, s in zip(fused_rects, fused_scores)],
            },
            'mask_filter': {
                'overlap_min': post_overlap,
                'overlaps': mask_overlaps,
                'kept_after_mask': kept_after_mask,
                'final_after_mask_nms': final_after_mask_nms
            }
        }

        # 取消模板 per-scale 预处理诊断输出（保持日志精简一致）

    out_path = out_dir / f"{image_stem}_ncc_full_log.json"
    try:
        import json
        with out_path.open('w', encoding='utf-8') as f:
            json.dump(log_out, f, ensure_ascii=False, indent=2)
        if logger:
            logger(f"[plan2] full-image logs saved: {out_path.as_posix()}")
    except Exception as e:
        if logger:
            logger(f"[plan2] full-image logs save error: {e}")
        else:
            raise
    return out_path


