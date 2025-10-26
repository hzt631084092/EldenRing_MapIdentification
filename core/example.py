#虽然叫example，但是这个文件非常关键千万别删
import cv2
import numpy as np
from .config import AppConfig


def _angle_ok(x1, y1, x2, y2, tol):
    """是否水平/垂直（相对0°/90°），返回(is_h, is_v)"""
    ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
    ang = ang if ang <= 90 else 180 - ang
    return (ang <= tol, ang >= 90 - tol)


def _two_peak_valid(profile, min_sep, max_sep, thresh_ratio):
    """1D 剖面的双峰验证：局部峰>阈值，且两峰间距在[min,max]"""
    p = profile.astype(np.float32)
    if p.size < max_sep + 5:
        return False
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 5), 0).ravel()
    T = np.percentile(p, 85) * thresh_ratio
    peaks = [i for i in range(1, len(p) - 1) if p[i] > p[i-1] and p[i] > p[i+1] and p[i] > T]
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            d = abs(peaks[j] - peaks[i])
            if min_sep <= d <= max_sep:
                return True
    return False


def _cluster_midpos(lines, axis='h', bin_size=12):
    """按中点位置（水平用 y，垂直用 x）做1D聚类，返回[(center, [lines...]), ...]"""
    if not lines:
        return []
    if axis == 'h':
        pos = [((l[1] + l[3]) / 2.0, l) for l in lines]
    else:
        pos = [((l[0] + l[2]) / 2.0, l) for l in lines]
    pos.sort(key=lambda t: t[0])
    clusters = []
    for p, L in pos:
        if not clusters or abs(p - clusters[-1][0]) > bin_size * 1.2:
            clusters.append([p, [L]])
        else:
            cpos, lst = clusters[-1]
            clusters[-1][0] = (cpos * len(lst) + p) / (len(lst) + 1)
            lst.append(L)
    clusters.sort(key=lambda c: len(c[1]), reverse=True)  # 以“支持数”排序
    return clusters


def detect_map_frame_cfg(root, img_bgr, logger=None, save_debug_override=None):
    """
    从配置加载参数，检测右侧地图方框。

    返回 (rect_abs, rect_roi)。rect = [x_left, y_top, x_right, y_bottom]
    """
    cfg = AppConfig(root)
    cfg.load()
    p = cfg.get('map_frame_detect', {}) or {}
    # 读取参数（全部来自配置）
    CANNY_LOW = int(p.get('canny_low', 80))
    CANNY_HIGH = int(p.get('canny_high', 180))
    HOUGH_THRESH = int(p.get('hough_thresh', 100))
    MAX_LINE_GAP = int(p.get('max_line_gap', 12))
    ANGLE_TOL_DEG = float(p.get('angle_tol_deg', 1.5))
    MINLEN_FRAC = float(p.get('minlen_frac', 0.30))
    BAND_TOP = float(p.get('band_top', 0.10))
    BAND_BOT = float(p.get('band_bot', 0.90))
    BAND_LFT = float(p.get('band_lft', 0.03))
    BAND_RGT = float(p.get('band_rgt', 0.97))
    PEAK_RATIO = float(p.get('peak_ratio', 0.50))
    PEAK_MIN = int(p.get('peak_min', 18))
    PEAK_MAX = int(p.get('peak_max', 60))
    CLUSTER_BIN = int(p.get('cluster_bin', 12))
    ASPECT_MIN = float(p.get('aspect_min', 0.92))
    ASPECT_MAX = float(p.get('aspect_max', 1.08))
    SAMPLE_N = int(p.get('sample_n', 21))
    COL_ROW_HALF = int(p.get('col_row_half', 40))
    ENABLE_CLAHE = bool(p.get('enable_clahe', True))
    CLAHE_CLIP = float(p.get('clahe_clip', 1.3))
    CLAHE_TILE = int(p.get('clahe_tile', 8))
    DO_SNAP = bool(p.get('do_snap', True))
    SNAP_INSET = int(p.get('snap_inset', 35))
    SNAP_H_UP = int(p.get('snap_h_up', 12))
    SNAP_H_DN = int(p.get('snap_h_dn', 40))
    SNAP_V_LF = int(p.get('snap_v_lf', 12))
    SNAP_V_RT = int(p.get('snap_v_rt', 40))
    MIN_WIDTH_FRAC = float(p.get('min_width_frac', 0.30))
    MIN_HEIGHT_FRAC = float(p.get('min_height_frac', 0.30))
    # 颜色+梯度吸附（阶段B）
    DO_COLOR_SNAP = bool(p.get('do_color_snap', True))
    COLOR_INSET = int(p.get('color_inset', 40))
    COLOR_CORNER_TRIM = int(p.get('color_corner_trim', 40))
    COLOR_MAX_SHIFT = int(p.get('color_max_shift', 28))
    MIN_COLOR_GAIN = float(p.get('min_color_gain', 0.05))

    if logger:
        logger(
            "Frame cfg: "
            f"canny=({CANNY_LOW},{CANNY_HIGH}), hough_thresh={HOUGH_THRESH}, gap={MAX_LINE_GAP}, "
            f"angle_tol={ANGLE_TOL_DEG}, minlen_frac={MINLEN_FRAC}, bands=({BAND_TOP},{BAND_BOT},{BAND_LFT},{BAND_RGT}), "
            f"peaks(ratio={PEAK_RATIO}, min={PEAK_MIN}, max={PEAK_MAX}), sample_n={SAMPLE_N}, half={COL_ROW_HALF}, "
            f"cluster_bin={CLUSTER_BIN}, aspect=({ASPECT_MIN},{ASPECT_MAX})"
        )

    # 调试输出准备
    from pathlib import Path
    import time
    SAVE_DBG = bool(p.get('save_frame_debug', True))
    if save_debug_override is not None:
        try:
            SAVE_DBG = bool(save_debug_override)
        except Exception:
            pass
    DBG_DIR = (Path(root) / (p.get('frame_debug_dir', 'outputs/frame_debug') or 'outputs/frame_debug'))
    if SAVE_DBG:
        DBG_DIR.mkdir(parents=True, exist_ok=True)

    H, W = img_bgr.shape[:2]
    x0 = W // 2
    roi = img_bgr[:, x0:]
    h, w = roi.shape[:2]
    if logger:
        logger(f"Image size: W={W}, H={H}; ROI(right-half): w={w}, h={h}, x0={x0}")
    if ENABLE_CLAHE:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
        L2 = clahe.apply(L)
        roi = cv2.cvtColor(cv2.merge([L2, A, B]), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    sobelx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(sobelx, sobely)

    edges = cv2.Canny(gray_blur, CANNY_LOW, CANNY_HIGH, apertureSize=3, L2gradient=True)
    min_h_len = int(MINLEN_FRAC * w)
    min_v_len = int(MINLEN_FRAC * h)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=HOUGH_THRESH,
        minLineLength=min(min_h_len, min_v_len), maxLineGap=MAX_LINE_GAP
    )
    if logger:
        ln = 0 if lines is None else lines.shape[0]
        logger(f"Hough lines: count={ln}, min_h_len={min_h_len}, min_v_len={min_v_len}")

    y_top_cut, y_bot_cut = int(BAND_TOP * h), int(BAND_BOT * h)
    x_l_cut, x_r_cut = int(BAND_LFT * w), int(BAND_RGT * w)

    candidates = []
    if lines is not None:
        for (x1, y1, x2, y2) in lines[:, 0, :]:
            xm, ym = (x1 + x2) // 2, (y1 + y2) // 2
            if not (x_l_cut <= xm <= x_r_cut and y_top_cut <= ym <= y_bot_cut):
                continue
            candidates.append((x1, y1, x2, y2))
    if logger:
        logger(
            f"Band cuts: x=[{x_l_cut},{x_r_cut}], y=[{y_top_cut},{y_bot_cut}]; "
            f"candidates={len(candidates)}"
        )

    valid_h, valid_v = [], []
    angle_h_cnt = angle_v_cnt = 0
    for (x1, y1, x2, y2) in candidates:
        is_h, is_v = _angle_ok(x1, y1, x2, y2, ANGLE_TOL_DEG)
        if is_h:
            angle_h_cnt += 1
            y = int(round((y1 + y2) / 2))
            xs = np.linspace(min(x1, x2) + 20, max(x1, x2) - 20, SAMPLE_N).astype(int)
            cols = [mag[max(0, y - COL_ROW_HALF):min(h, y + COL_ROW_HALF), x] for x in xs if 0 <= x < w]
            if len(cols) < 2:
                continue
            profile = np.mean(np.stack(cols, axis=1), axis=1)
            if _two_peak_valid(profile, PEAK_MIN, PEAK_MAX, PEAK_RATIO):
                valid_h.append((x1, y1, x2, y2))
        elif is_v:
            angle_v_cnt += 1
            x = int(round((x1 + x2) / 2))
            ys = np.linspace(min(y1, y2) + 20, max(y1, y2) - 20, SAMPLE_N).astype(int)
            rows = [mag[y, max(0, x - COL_ROW_HALF):min(w, x + COL_ROW_HALF)] for y in ys if 0 <= y < h]
            if len(rows) < 2:
                continue
            profile = np.mean(np.stack(rows, axis=0), axis=0)
            if _two_peak_valid(profile, PEAK_MIN, PEAK_MAX, PEAK_RATIO):
                valid_v.append((x1, y1, x2, y2))
    if logger:
        logger(
            f"Angle-pass: H={angle_h_cnt}, V={angle_v_cnt}; Peak-pass: H={len(valid_h)}, V={len(valid_v)}"
        )

    h_clusters = _cluster_midpos(valid_h, 'h', CLUSTER_BIN)
    v_clusters = _cluster_midpos(valid_v, 'v', CLUSTER_BIN)
    if len(h_clusters) < 2 or len(v_clusters) < 2:
        if logger:
            logger("Frame detect: insufficient clusters")
        # 失败也输出调试线
        if SAVE_DBG:
            dbg = img_bgr.copy()
            for (x1, y1, x2, y2) in candidates:
                cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 255, 255), 2)
            for (x1, y1, x2, y2) in (valid_h + valid_v):
                cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 200, 0), 3)
            out_path = DBG_DIR / f"frame_debug_fail_clusters_{int(time.time())}.png"
            cv2.imwrite(str(out_path), dbg)
            if logger:
                logger(f"Frame debug saved: {out_path.as_posix()}")
        return None, None
    if logger:
        logger(
            f"Clusters: H={len(h_clusters)} (centers={[round(c[0],1) for c in h_clusters[:3]]}), "
            f"V={len(v_clusters)} (centers={[round(c[0],1) for c in v_clusters[:3]]})"
        )

    def _pair_list(clusters, need_span, top_k=12, max_pairs=48):
        """生成满足最小跨度的簇配对列表：[(lo, hi, span, support_sum)].

        - clusters: [[center, [lines...]], ...]，已按支持数降序
        - need_span: 最小跨度像素
        - top_k: 参与配对的簇数量上限
        - max_pairs: 返回的配对上限
        """
        sel = clusters[:top_k]
        centers = [float(c[0]) for c in sel]
        supports = [len(c[1]) for c in sel]
        pairs = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                span = abs(centers[j] - centers[i])
                if span >= need_span:
                    a, b = centers[i], centers[j]
                    sup = supports[i] + supports[j]
                    pairs.append((int(round(min(a, b))), int(round(max(a, b))), float(span), int(sup)))
        # 先按跨度降序，再按支持数降序做一个粗排序
        pairs.sort(key=lambda t: (t[2], t[3]), reverse=True)
        return pairs[:max_pairs]

    def _best_pair(clusters, need_span):
        pairs = _pair_list(clusters, need_span, top_k=12, max_pairs=48)
        if not pairs:
            return None
        # 旧逻辑：最大跨度优先
        lo, hi, span, _ = pairs[0]
        return (lo, hi, span)

    min_h_span = int(MIN_HEIGHT_FRAC * h)
    min_w_span = int(MIN_WIDTH_FRAC * w)
    # 二级排序：满足最小跨度前提下，优先 ratio≈1.0，其次支持数更高
    h_pairs = _pair_list(h_clusters, min_h_span, top_k=12, max_pairs=48)
    v_pairs = _pair_list(v_clusters, min_w_span, top_k=12, max_pairs=48)
    best_combo = None
    best_key = None
    for (yt_lo, yt_hi, h_span, h_sup) in h_pairs[:24]:
        for (xl_lo, xl_hi, w_span, v_sup) in v_pairs[:24]:
            height = max(1.0, float(h_span))
            width = float(w_span)
            ratio = width / height
            ratio_dist = abs(ratio - 1.0)
            # key: 先最小 ratio 距离（越接近1.0越好），其次总支持数更高，其次总跨度更大
            key = ( -ratio_dist, (h_sup + v_sup), (w_span + h_span) )
            if (ASPECT_MIN <= ratio <= ASPECT_MAX):
                if best_key is None or key > best_key:
                    best_key = key
                    best_combo = (yt_lo, yt_hi, xl_lo, xl_hi, h_span, w_span, ratio)
    if best_combo is None:
        # 回退到旧逻辑
        hp = _best_pair(h_clusters, min_h_span)
        vp = _best_pair(v_clusters, min_w_span)
        if logger:
            logger(f"Best spans: H={hp[2] if hp else 0} (need>={min_h_span}), V={vp[2] if vp else 0} (need>={min_w_span})")
        if not hp or not vp:
            if logger:
                logger("Frame spans too small -> reject")
            if SAVE_DBG:
                dbg = img_bgr.copy()
                for (x1, y1, x2, y2) in candidates:
                    cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 255, 255), 2)
                for (x1, y1, x2, y2) in (valid_h + valid_v):
                    cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 200, 0), 3)
                out_path = DBG_DIR / f"frame_debug_fail_span_{int(time.time())}.png"
                cv2.imwrite(str(out_path), dbg)
                if logger:
                    logger(f"Frame debug saved: {out_path.as_posix()}")
            return None, None
        y_top, y_bot, _ = hp
        x_left, x_right, _ = vp
    else:
        y_top, y_bot, x_left, x_right, h_span, w_span, ratio = best_combo
        if logger:
            logger(f"Pair chosen by ratio-first: H={h_span:.1f}, V={w_span:.1f}, ratio={ratio:.3f}")

    width = (x_right - x_left)
    height = max(1, (y_bot - y_top))
    ratio = width / height
    if not (ASPECT_MIN <= ratio <= ASPECT_MAX):
        if logger:
            logger(f"Frame aspect invalid: ratio={ratio:.3f}, width={width}, height={height}, rect=[{x_left},{y_top},{x_right},{y_bot}]")
        if SAVE_DBG:
            dbg = img_bgr.copy()
            for (x1, y1, x2, y2) in candidates:
                cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 255, 255), 2)
            for (x1, y1, x2, y2) in (valid_h + valid_v):
                cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 200, 0), 3)
            # 画不通过的矩形轮廓（灰色）
            xa, ya, xb, yb = x_left + (W // 2), y_top, x_right + (W // 2), y_bot
            cv2.rectangle(dbg, (xa, ya), (xb, yb), (128, 128, 128), 3)
            out_path = DBG_DIR / f"frame_debug_fail_aspect_{int(time.time())}.png"
            cv2.imwrite(str(out_path), dbg)
            if logger:
                logger(f"Frame debug saved: {out_path.as_posix()}")
        return None, None

    # 粗框（簇配对得到的初始矩形，未吸附）
    rect_spans = [x_left, y_top, x_right, y_bot]
    rect_roi = [x_left, y_top, x_right, y_bot]
    # 贴边吸附（阶段A细化）：用 sobel 梯度条带在近邻带内再精找一次四边
    if DO_SNAP and rect_roi is not None:
        xl, yt, xr, yb = rect_roi
        def snap_h(y_guess, x1, x2, up, dn):
            y_start, y_end = max(0, y_guess - up), min(h, y_guess + dn)
            strip = np.abs(sobely[y_start:y_end, x1:x2]).sum(axis=1)
            return y_start + int(strip.argmax()) if strip.size > 0 else y_guess
        def snap_v(x_guess, y1, y2, lf, rt):
            x_start, x_end = max(0, x_guess - lf), min(w, x_guess + rt)
            strip = np.abs(sobelx[y1:y2, x_start:x_end]).sum(axis=0)
            return x_start + int(strip.argmax()) if strip.size > 0 else x_guess
        xl2 = snap_v(xl + 6, yt + SNAP_INSET, yb - SNAP_INSET, SNAP_V_LF, SNAP_V_RT)
        xr2 = snap_v(xr - 6, yt + SNAP_INSET, yb - SNAP_INSET, SNAP_V_RT, SNAP_V_LF)
        yt2 = snap_h(yt + 6, xl2 + SNAP_INSET, xr2 - SNAP_INSET, SNAP_H_UP, SNAP_H_DN)
        yb2 = snap_h(yb - 6, xl2 + SNAP_INSET, xr2 - SNAP_INSET, SNAP_H_DN, SNAP_H_UP)
        rect_after_grad = [xl2, yt2, xr2, yb2]
        # 记录阶段A位移
        if logger:
            logger(f"Gradient snap applied: dx_l={xl2 - xl}, dx_r={xr - xr2}, dy_top={yt2 - yt}, dy_bot={yb - yb2}")
        rect_roi = rect_after_grad[:]

    # 颜色+梯度吸附（阶段B）：向“内侧”限定带内寻找更白、更细的 UI 框
    if DO_COLOR_SNAP and rect_roi is not None:
        xl, yt, xr, yb = rect_roi
        # 评分：RGB 近白 + L 提示 - 色度/饱和度 + 微梯度，并做低频抑制
        B, G, R = cv2.split(roi)
        min_ch = np.minimum(np.minimum(R, G), B).astype(np.float32) / 255.0
        spread = (np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)).astype(np.float32) / 255.0
        Wrgb = min_ch - 0.6 * spread
        L, a, b = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB))
        chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)
        S = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
        gray_for_grad = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        Gmag = np.hypot(cv2.Sobel(gray_for_grad, cv2.CV_32F, 1, 0, 3), cv2.Sobel(gray_for_grad, cv2.CV_32F, 0, 1, 3))
        Gmag /= (np.max(Gmag) + 1e-6)
        Wscore = (0.70 * Wrgb + 0.25 * (L.astype(np.float32) / 255.0) - 0.012 * chroma - 0.002 * S + 0.003 * Gmag)
        Wscore = Wscore - 0.35 * cv2.blur(Wscore, (9, 9))
        # 仅在内侧窄带搜索，限定最大位移
        cx1 = max(xl + 10, xl + COLOR_INSET) + COLOR_CORNER_TRIM
        cx2 = min(xr - 10, xr - COLOR_INSET) - COLOR_CORNER_TRIM
        ry1 = max(yt + 10, yt + COLOR_INSET) + COLOR_CORNER_TRIM
        ry2 = min(yb - 10, yb - COLOR_INSET) - COLOR_CORNER_TRIM
        # 顶边（向下搜）
        strip_top = Wscore[yt: min(h, yt + COLOR_INSET * 2), max(0, cx1): min(w, cx2)]
        if strip_top.size > 0:
            prof_top = strip_top.mean(axis=1)
            base_top = float(prof_top[0])
            dy_top = int(np.argmax(prof_top))
            peak_top = float(prof_top[dy_top])
            if (peak_top - base_top) < MIN_COLOR_GAIN:
                dy_top = 0
        else:
            dy_top = 0
        dy_top = min(dy_top, COLOR_MAX_SHIFT)
        # 底边（向上搜）
        strip_bot = Wscore[max(0, yb - COLOR_INSET * 2): yb, max(0, cx1): min(w, cx2)]
        dy_bot = 0
        if strip_bot.size > 0:
            prof = strip_bot.mean(axis=1)[::-1]
            base_bot = float(prof[0])
            dy_bot = int(np.argmax(prof))
            peak_bot = float(prof[dy_bot])
            if (peak_bot - base_bot) < MIN_COLOR_GAIN:
                dy_bot = 0
        dy_bot = min(dy_bot, COLOR_MAX_SHIFT)
        # 左边（向右搜）
        strip_left = Wscore[max(0, ry1): min(h, ry2), xl: min(w, xl + COLOR_INSET * 2)]
        if strip_left.size > 0:
            prof_left = strip_left.mean(axis=0)
            base_l = float(prof_left[0])
            dx_l = int(np.argmax(prof_left))
            peak_l = float(prof_left[dx_l])
            if (peak_l - base_l) < MIN_COLOR_GAIN:
                dx_l = 0
        else:
            dx_l = 0
        dx_l = min(dx_l, COLOR_MAX_SHIFT)
        # 右边（向左搜）
        strip_right = Wscore[max(0, ry1): min(h, ry2), max(0, xr - COLOR_INSET * 2): xr]
        dx_r = 0
        if strip_right.size > 0:
            prof = strip_right.mean(axis=0)[::-1]
            base_r = float(prof[0])
            dx_r = int(np.argmax(prof))
            peak_r = float(prof[dx_r])
            if (peak_r - base_r) < MIN_COLOR_GAIN:
                dx_r = 0
        dx_r = min(dx_r, COLOR_MAX_SHIFT)
        rect_after_color = [xl + dx_l, yt + dy_top, xr - dx_r, yb - dy_bot]
        rect_roi = rect_after_color[:]
        if logger:
            logger(f"Color snap applied: dx_l={dx_l}, dx_r={dx_r}, dy_top={dy_top}, dy_bot={dy_bot}")
    # 使用最终 rect_roi 计算 rect_abs（确保阶段B吸附结果生效）
    xa_roi, ya_roi, xb_roi, yb_roi = rect_roi
    rect_abs = [xa_roi + (W // 2), ya_roi, xb_roi + (W // 2), yb_roi]
    if logger:
        # 同时输出三个阶段矩形，便于调试
        rs0 = [rect_spans[0] + (W // 2), rect_spans[1], rect_spans[2] + (W // 2), rect_spans[3]]
        if 'rect_after_grad' in locals():
            rag = [rect_after_grad[0] + (W // 2), rect_after_grad[1], rect_after_grad[2] + (W // 2), rect_after_grad[3]]
            logger(f"Frame rect(A:grad): abs={rag}, roi={rect_after_grad}")
        if 'rect_after_color' in locals():
            rac = [rect_after_color[0] + (W // 2), rect_after_color[1], rect_after_color[2] + (W // 2), rect_after_color[3]]
            logger(f"Frame rect(B:color): abs={rac}, roi={rect_after_color}")
        logger(f"Frame rect(0:init): abs={rs0}, roi={rect_spans}")
        logger(f"Frame rect: abs={rect_abs}, roi={rect_roi}")
    # 成功也保存一次调试线
    if SAVE_DBG:
        dbg = img_bgr.copy()
        for (x1, y1, x2, y2) in candidates:
            cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 255, 255), 2)
        for (x1, y1, x2, y2) in (valid_h + valid_v):
            cv2.line(dbg, (x1 + (W // 2), y1), (x2 + (W // 2), y2), (0, 200, 0), 3)
        # 绘制三个阶段矩形：初始（灰）、阶段A（粉红）、阶段B（最终-大红）
        x0a, y0a, x0b, y0b = rect_spans[0] + (W // 2), rect_spans[1], rect_spans[2] + (W // 2), rect_spans[3]
        cv2.rectangle(dbg, (x0a, y0a), (x0b, y0b), (128, 128, 128), 2)
        if 'rect_after_grad' in locals():
            xaA, yaA, xbA, ybA = rect_after_grad[0] + (W // 2), rect_after_grad[1], rect_after_grad[2] + (W // 2), rect_after_grad[3]
            cv2.rectangle(dbg, (xaA, yaA), (xbA, ybA), (255, 192, 203), 2)  # 粉红：阶段A
        # 最终成框（大红）
        xaF, yaF, xbF, ybF = rect_abs
        cv2.rectangle(dbg, (xaF, yaF), (xbF, ybF), (255, 0, 0), 3)
        out_path = DBG_DIR / f"frame_debug_ok_{int(time.time())}.png"
        cv2.imwrite(str(out_path), dbg)
        if logger:
            logger(f"Frame debug saved: {out_path.as_posix()}")
    return rect_abs, rect_roi


