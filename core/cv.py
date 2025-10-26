from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Callable
from pathlib import Path
import cv2
import numpy as np
import time

from .data import ICON_ASSETS, COORD_BASE_SIZE, MAPS, POIS_BY_MAP
from .config import AppConfig
# 兼容处理：example.py 已移除时，提供降级占位实现
try:
    from .example import detect_map_frame_cfg  # type: ignore
except Exception:
    def detect_map_frame_cfg(root, img_bgr, logger=None):
        """
        JSDoc:
        - 目的: 占位实现，避免因示例文件移除导致导入失败。
        - 返回: (None, None) 表示未检测到矩形框，调用方将走圆检测或直接返回。
        - 扩展: 如需恢复方框检测，请将原实现迁移至新模块并在此导入。
        """
        if logger:
            logger("[cv] detect_map_frame_cfg fallback: example.py missing -> return None")
        return None, None
from .patterns_loader import PatternDB
from .patterns import score_rows_by_patterns


class POIRecognizer:
    def __init__(self, root: Path):
        self.root = Path(root)
        # 静态UI图标（兜底）
        self.templates = {
            'church': self._load_img(ICON_ASSETS['church']),
            'mage': self._load_img(ICON_ASSETS['mage']),
            'village': self._load_img(ICON_ASSETS['village']),
        }
        self.gray_templates: Dict[str, np.ndarray] = {}
        self.edge_templates: Dict[str, np.ndarray] = {}
        for k, img in list(self.templates.items()):
            if img is None:
                continue
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            e = cv2.Canny(g, 50, 150)
            self.gray_templates[k] = g
            self.edge_templates[k] = e
        # 动态学习模板（来自 pattern-zh-CN）
        self.learned_gray: Dict[str, List[np.ndarray]] = {'church': [], 'mage': [], 'village': []}
        self.learned_edge: Dict[str, List[np.ndarray]] = {'church': [], 'mage': [], 'village': []}
        self._learned_ready = False

    def _load_img(self, rel: str):
        p = (self.root / rel).as_posix()
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        return img

    def _to_gray(self, img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    def _enhance_contrast(self, gray: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _detect_map_circle_multi(self, gray: np.ndarray, logger: Optional[Callable[[str], None]]) -> Optional[Tuple[int, int, int]]:
        """在灰度图上检测世界地图的圆形边界。

        - 读取配置中的多档霍夫高阈值（full_map_hough_circle_thres）。
        - 仅在右侧地图面板矩形区域内检测，可通过配置 `map_panel_roi` 指定；
          形如 [x_ratio, y_ratio, w_ratio, h_ratio]，默认 [0.50, 0.05, 0.48, 0.90]。
        - 使用几何容差：full_map_error_threshold（严格）与 earth_shifting_error_threshold（宽松）
          同时校验中心偏移与半径偏差（半径偏差相对标准半径的比例）。
        - 尺度自适应：按当前图像短边相对 768 的比例缩放容差像素值。
        """
        h, w = gray.shape[:2]
        cfg = AppConfig(self.root)
        cfg.load()
        param1_list = cfg.hough_thresholds
        # 像素级容差按“面板短边”相对 768 的比例缩放（更贴近原版行为）
        # 注意：需先得到面板 ROI 尺寸，下面会计算 panel_scale 再求容差
        rel_tol_ratio = float(cfg.get('center_rel_tolerance_ratio', 0.02))
        # 面板矩形（相对比例）
        x_r, y_r, w_r, h_r = (cfg.get('map_panel_roi', [0.50, 0.05, 0.48, 0.90]) or [0.50, 0.05, 0.48, 0.90])
        rx0 = int(w * float(x_r))
        ry0 = int(h * float(y_r))
        rw_ = int(w * float(w_r))
        rh_ = int(h * float(h_r))
        rx1 = min(w, rx0 + rw_)
        ry1 = min(h, ry0 + rh_)
        roi_gray = gray[ry0:ry1, rx0:rx1].copy()
        panel_scale = max(1.0e-6, min(rw_, rh_) / float(COORD_BASE_SIZE))
        strict_tol = int(max(1, int(cfg.get('full_map_error_threshold', 20)) * panel_scale))
        loose_tol = int(max(1, int(cfg.get('earth_shifting_error_threshold', 50)) * panel_scale))
        if logger:
            logger(f"Panel ROI: ({rx0},{ry0}) {rw_}x{rh_}")

        for param1 in param1_list:
            dp = 1.2
            minDist = min(h, w) // 2
            param2 = 30
            # 基于面板期望半径的窄带搜索
            exp_r = min(rw_, rh_) // 2
            search_ratio = float(cfg.get('hough_radius_search_ratio', 0.05))
            minRadius = max(12, int(exp_r * (1.0 - search_ratio)))
            maxRadius = int(exp_r * (1.0 + search_ratio))
            circles = cv2.HoughCircles(
                roi_gray,
                cv2.HOUGH_GRADIENT,
                dp,
                minDist,
                param1=param1,
                param2=param2,
                minRadius=minRadius,
                maxRadius=maxRadius,
            )
            if circles is None or len(circles) == 0:
                if logger:
                    logger(f"Hough circle miss: param1={param1}")
                continue

            c = np.uint16(np.around(circles))[0][0]
            cx, cy, r = int(c[0]) + rx0, int(c[1]) + ry0, int(c[2])
            # 以面板中心为参考
            ex = rx0 + rw_ // 2
            ey = ry0 + rh_ // 2
            dx = abs(cx - ex)
            dy = abs(cy - ey)
            center_ok = (dx <= strict_tol and dy <= strict_tol)
            center_ok_loose = (dx <= loose_tol and dy <= loose_tol)
            # 半径一致性（期望半径=面板短边/2）
            r_err = abs(r - exp_r)
            r_rel_tol = int(exp_r * float(cfg.get('radius_rel_tolerance_ratio', 0.02)))
            if logger:
                logger(f"Hough circle hit: p1={param1}, center=({cx},{cy}), r={r}, panel_center=({ex},{ey}), dx={dx}, dy={dy}, r_err={r_err}, exp_r={exp_r}")
            # 严格容差命中：直接接受；否则在地形错位容差或相对容差内也可接受
            rel_ok = (dx <= int(rw_ * rel_tol_ratio) and dy <= int(rh_ * rel_tol_ratio))
            radius_ok = (r_err <= r_rel_tol)
            if center_ok and radius_ok:
                if logger:
                    logger("Accept circle: strict tolerance (center+radius)")
                return cx, cy, r
            if center_ok_loose and radius_ok:
                if logger:
                    logger("Accept circle: loose tolerance (center+radius)")
                return cx, cy, r
            if rel_ok and radius_ok:
                if logger:
                    logger("Accept circle: relative tolerance (center+radius)")
                return cx, cy, r
            # 否则继续尝试下一档参数
        return None

    def _detect_frame_then_circle(self, img_color: np.ndarray, logger: Optional[Callable[[str], None]]):
        """仅检测矩形边框；成功则以中心/短边确定圆；失败返回 None。"""
        rect_abs, rect_roi = detect_map_frame_cfg(self.root, img_color, logger)
        if rect_abs is not None:
            x1, y1, x2, y2 = rect_abs
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            # 半径按方框短边的一半（回归 0.5 基准）
            r = min(x2 - x1, y2 - y1) // 2
            if logger:
                logger(f"Use frame center as circle: center=({cx},{cy}), r={r}")
            # 额外输出：保存矩形方框裁剪图
            try:
                cfg = AppConfig(self.root)
                cfg.load()
                if bool(cfg.get('save_frame_bbox', True)):
                    out_rel = cfg.get('frame_bbox_dir', 'outputs/frames') or 'outputs/frames'
                    out_dir = (Path(self.root) / out_rel)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    crop = img_color[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    base = f"frame_{int(time.time())}.png"
                    out_path = out_dir / base
                    cv2.imwrite(str(out_path), crop)
                    if logger:
                        logger(f"Frame bbox saved: {out_path.as_posix()}")
            except Exception as e:
                if logger:
                    logger(f"Save frame bbox failed: {e}")
            return (cx, cy, r)
        return None

    def _crop_to_768(self,
                     img: np.ndarray,
                     circle: Tuple[int, int, int],
                     logger: Optional[Callable[[str], None]],
                     src_path: Optional[Path] = None,
                     save_tag: Optional[str] = None) -> np.ndarray:
        """将指定圆心与半径裁剪为方形区域、套用圆形遮罩并缩放至基准尺寸。

        设计原因：后续模板与几何匹配皆基于统一坐标系，需将不同分辨率/比例的截图
        归一化至固定尺寸，同时以圆形遮罩抑制圆外噪声干扰。此处允许通过 `save_tag`
        生成带标签的输出文件，便于对不同半径策略进行离线对比评估（扩展点：半径网格搜索）。

        参数:
        - img: 输入原图（BGR）。
        - circle: (cx, cy, r) 圆心与半径（像素）。
        - logger: 可选日志函数。
        - src_path: 源文件路径；用于命名输出文件。
        - save_tag: 额外保存标签（例如 'r48'），用于区分不同半径版本。

        返回:
        - 归一化后的 768x768 图像（BGR）。
        """
        cx, cy, r = circle
        h, w = img.shape[:2]
        side = int(2 * r)
        x0 = max(0, cx - r)
        y0 = max(0, cy - r)
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        roi = img[y0:y1, x0:x1]
        if logger:
            logger(f"Crop ROI: x0={x0}, y0={y0}, side={side}, roi_shape={(roi.shape[1] if roi.size else 0)}x{(roi.shape[0] if roi.size else 0)}")
        if roi.size == 0:
            if logger:
                logger("Crop ROI empty, fallback full resize")
            return cv2.resize(img, (COORD_BASE_SIZE, COORD_BASE_SIZE), interpolation=cv2.INTER_AREA)
        rh, rw = roi.shape[:2]
        pad_top = pad_bottom = pad_left = pad_right = 0
        if rh > rw:
            diff = rh - rw
            pad_left = diff // 2
            pad_right = diff - pad_left
        elif rw > rh:
            diff = rw - rh
            pad_top = diff // 2
            pad_bottom = diff - pad_top
        roi_sq = cv2.copyMakeBorder(roi, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
        # 圆形遮罩
        mask = np.zeros(roi_sq.shape[:2], dtype=np.uint8)
        rr = min(roi.shape[0], roi.shape[1]) // 2
        cv2.circle(mask, (roi_sq.shape[1] // 2, roi_sq.shape[0] // 2), rr, 255, -1)
        roi_sq_masked = cv2.bitwise_and(roi_sq, roi_sq, mask=mask)
        norm = cv2.resize(roi_sq_masked, (COORD_BASE_SIZE, COORD_BASE_SIZE), interpolation=cv2.INTER_AREA)
        if logger:
            logger(f"Crop->square: roi=({rw}x{rh}), pad=({pad_left},{pad_right},{pad_top},{pad_bottom}) -> 768x768")
        # 保存圆形裁剪图（受配置控制）
        try:
            cfg = AppConfig(self.root)
            cfg.load()
            save_enabled = bool(cfg.get('save_cropped_map', True))
            out_rel = cfg.get('cropped_map_dir', 'outputs/crops') or 'outputs/crops'
            if logger:
                logger(f"Cropped map config: enabled={save_enabled}, dir={out_rel}")
            if save_enabled:
                out_dir = (Path(self.root) / out_rel)
                out_dir.mkdir(parents=True, exist_ok=True)
                base = f"crop_{int(time.time())}.png"
                if src_path is not None:
                    tag_suffix = f"_{save_tag}" if save_tag else ""
                    base = f"{Path(src_path).stem}_crop{tag_suffix}.png"
                out_path = out_dir / base
                ok = cv2.imwrite(str(out_path), norm)
                if logger:
                    logger("Cropped map saved: {path}".format(path=out_path.as_posix()) if ok else "Cropped map save returned False")
            else:
                if logger:
                    logger("Cropped map saving disabled by config")
        except Exception as e:
            if logger:
                logger(f"Save cropped map failed: {e}")
        return norm

    def _ensure_learned_templates(self, dataset, map_name: Optional[str], logger: Optional[Callable[[str], None]], sample_per_type: int = 3, roi: int = 44):
        if self._learned_ready:
            return
        try:
            seeds = dataset.filter_seeds(None, map_name) if map_name else dataset.all_seeds()
            taken = {'church': 0, 'mage': 0, 'village': 0}
            for s in seeds:
                sn = s.get('seedNumber')
                if not sn:
                    continue
                seed_str = f"{int(sn):03d}"
                img_path = self.root / 'assets' / 'pattern-zh-CN' / f'{seed_str}.jpg'
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                gh, gw = img.shape[:2]
                gray = self._enhance_contrast(self._to_gray(img))
                for poi in (s.get('pois') or {}).values():
                    t = poi.get('type')
                    if t not in ('church', 'mage', 'village'):
                        continue
                    if taken[t] >= sample_per_type:
                        continue
                    px = int(poi.get('coordinates', {}).get('x', 0))
                    py = int(poi.get('coordinates', {}).get('y', 0))
                    sx = gw / float(COORD_BASE_SIZE)
                    sy = gh / float(COORD_BASE_SIZE)
                    cx = int(px * sx)
                    cy = int(py * sy)
                    x0 = max(0, cx - roi)
                    y0 = max(0, cy - roi)
                    x1 = min(gw, cx + roi)
                    y1 = min(gh, cy + roi)
                    patch = gray[y0:y1, x0:x1]
                    if patch.size == 0 or min(patch.shape[:2]) < 12:
                        continue
                    edge = cv2.Canny(patch, 50, 150)
                    self.learned_gray[t].append(patch)
                    self.learned_edge[t].append(edge)
                    taken[t] += 1
                if all(taken[k] >= sample_per_type for k in taken):
                    break
            self._learned_ready = True
            if logger:
                logger(f"Learned templates from patterns: church={taken['church']}, mage={taken['mage']}, village={taken['village']}")
        except Exception as e:
            self._learned_ready = True
            if logger:
                logger(f"Learned template error: {e}")

    def _try_match(self, tmpl: np.ndarray, roi: np.ndarray, scales: Tuple[float, ...]) -> float:
        if roi.shape[0] < 12 or roi.shape[1] < 12:
            return -1.0
        score = -1.0
        for s in scales:
            th = max(12, int(tmpl.shape[0] * s))
            tw = max(12, int(tmpl.shape[1] * s))
            resized = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            if roi.shape[0] >= th and roi.shape[1] >= tw:
                res = cv2.matchTemplate(roi, resized, cv2.TM_CCOEFF_NORMED)
                _, m, _, _ = cv2.minMaxLoc(res)
                if m > score:
                    score = m
        return score

    def _match_pois_on_norm(self, norm_gray: np.ndarray, norm_edge: np.ndarray, pois: List[dict],
                             match_scales=(0.9, 1.0, 1.1), roi_size=64, score_th=0.55,
                             logger: Optional[Callable[[str], None]] = None) -> Dict[int, str]:
        result: Dict[int, str] = {}
        for poi in pois:
            cx = int(poi['x'])
            cy = int(poi['y'])
            x0 = max(0, cx - roi_size // 2)
            y0 = max(0, cy - roi_size // 2)
            x1 = min(COORD_BASE_SIZE, x0 + roi_size)
            y1 = min(COORD_BASE_SIZE, y0 + roi_size)
            roi_g = norm_gray[y0:y1, x0:x1]
            roi_e = norm_edge[y0:y1, x0:x1]
            if roi_g.size == 0:
                result[poi['id']] = 'unknown'
                continue
            best_label = 'unknown'
            best_score = -1.0
            for label in ('church', 'mage', 'village'):
                for tmpl in self.learned_gray.get(label, []):
                    sc = self._try_match(tmpl, roi_g, match_scales)
                    if sc > best_score:
                        best_score, best_label = sc, label
                for tmpl in self.learned_edge.get(label, []):
                    sc = self._try_match(tmpl, roi_e, match_scales)
                    if sc > best_score:
                        best_score, best_label = sc, label
                g = self.gray_templates.get(label)
                e = self.edge_templates.get(label)
                if g is not None:
                    sc = self._try_match(g, roi_g, match_scales)
                    if sc > best_score:
                        best_score, best_label = sc, label
                if e is not None:
                    sc = self._try_match(e, roi_e, match_scales)
                    if sc > best_score:
                        best_score, best_label = sc, label
            result[poi['id']] = best_label if best_score >= score_th else 'unknown'
            if logger:
                logger(f"POI {poi['id']} -> {result[poi['id']]} (score={best_score:.3f})")
        return result

    def infer_poi_types(self,
                        screenshot_path: Path,
                        pois: List[dict],
                        canvas_size: int,
                        map_name: Optional[str] = None,
                        dataset=None,
                        match_scales=(0.9, 1.0, 1.1),
                        roi_size=64,
                        score_th=0.55,
                        logger: Optional[Callable[[str], None]] = None) -> Dict[int, str]:
        img = cv2.imread(str(screenshot_path), cv2.IMREAD_COLOR)
        if img is None:
            if logger:
                logger("Load screenshot failed")
            return {}
        if logger:
            logger(f"Image loaded: shape={img.shape[1]}x{img.shape[0]}")
        g0 = self._enhance_contrast(self._to_gray(img))
        # 新流程：仅矩形检测；失败即视为非地图视图
        circle = self._detect_frame_then_circle(img, logger)
        if circle is None:
            if logger:
                logger("No map frame detected -> treat as non-map view")
            return {p['id']: 'unknown' for p in pois}
        if logger:
            cx, cy, r = circle
            logger(f"Circle accepted: cx={cx}, cy={cy}, r={r}")
        norm_img = self._crop_to_768(img, circle, logger, screenshot_path)
        # --- 识别流程暂时停用说明 ---
        # 效果问题：圆形裁剪后的模板匹配（学习模板 + 兜底模板，灰度/边缘、多尺度）在实际场景中稳定性不足。
        # 调整方向：后续将在 frames（矩形边框裁出的方形图）基础上，按新的策略重构 POI/地形判别流程。
        # 暂停执行：保留下方逻辑作为参考，但当前直接返回 unknown，避免误导筛选结果。
        # 若需恢复旧逻辑，请恢复下方代码块。

        # norm_gray = self._enhance_contrast(self._to_gray(norm_img))
        # norm_edge = cv2.Canny(norm_gray, 50, 150)
        # if dataset is not None:
        #     self._ensure_learned_templates(dataset, map_name, logger)
        # return self._match_pois_on_norm(norm_gray, norm_edge, pois, match_scales, roi_size, score_th, logger)

        return {p['id']: 'unknown' for p in pois}

    def auto_detect_map_and_nightlord(self,
                                      screenshot_path: Path,
                                      dataset,
                                      logger: Optional[Callable[[str], None]] = None) -> Tuple[Optional[str], Dict[int, str], Optional[str], Optional[int]]:
        img = cv2.imread(str(screenshot_path), cv2.IMREAD_COLOR)
        if img is None:
            if logger:
                logger("Load screenshot failed")
            return None, {}, None, None
        if logger:
            logger(f"Image loaded: shape={img.shape[1]}x{img.shape[0]}")
        g0 = self._enhance_contrast(self._to_gray(img))
        circle = self._detect_frame_then_circle(img, logger)
        if circle is None:
            if logger:
                logger("No map frame detected -> cannot auto-detect map/nightlord")
            return None, {}, None, None
        if logger:
            cx, cy, r = circle
            logger(f"Circle accepted: cx={cx}, cy={cy}, r={r}")
        norm_img = self._crop_to_768(img, circle, logger, screenshot_path)
        norm_gray = self._enhance_contrast(self._to_gray(norm_img))

        pdb = PatternDB(self.root)
        pdb.load()
        best_row, best_score, evidence = score_rows_by_patterns(self.root, norm_gray, 'ALL', pdb, logger)
        if logger:
            logger(f"Rows scoring -> best_score={best_score}")
        MIN_SCORE = 6
        if not best_row or best_score < MIN_SCORE:
            if logger:
                logger(f"Score below threshold ({best_score} < {MIN_SCORE}) -> insufficient evidence")
            return None, {}, None, None

        nightlord_val = best_row.get('NightLord')
        nightlord_name = None
        if isinstance(nightlord_val, int):
            nightlord_name = pdb.name_of(nightlord_val) or str(nightlord_val)
        elif isinstance(nightlord_val, str):
            nightlord_name = nightlord_val

        map_special = best_row.get('Special')
        map_label = str(map_special) if map_special is not None else None
        seed_num = int(best_row.get('id', 0))
        return map_label, {}, nightlord_name, seed_num
