from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Callable, Set
import re
import cv2
import numpy as np
import csv

from .data import COORD_BASE_SIZE
from .patterns_loader import PatternDB
from .config import AppConfig
import json
import math

# === 工具 ===

def _load_png_rgba(path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None
    if img.ndim == 3 and img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        gray = cv2.cvtColor(cv2.merge([b, g, r]), cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(a, 10, 255, cv2.THRESH_BINARY)[1]
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)[1]
    return gray, mask


def _masked_ncc(roi: np.ndarray, tpl: np.ndarray, mask: np.ndarray) -> float:
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return -1.0
    try:
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCORR_NORMED, mask=mask)
        _, m, _, _ = cv2.minMaxLoc(res)
        return float(m)
    except Exception:
        return -1.0

# === Treasure ===

def _load_treasure_templates(root: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    tpl_dir = root / 'data' / 'treasures'
    templates: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if not tpl_dir.exists():
        return templates
    for p in tpl_dir.iterdir():
        m = re.match(r'treasure_(\d+)\.png$', p.name)
        if not m:
            continue
        code = int(m.group(1))
        gray, mask = _load_png_rgba(p)
        if gray is None or mask is None:
            continue
        templates[code] = (gray, mask)
    return templates


def _best_treasure(norm_gray: np.ndarray,
                   templates: Dict[int, Tuple[np.ndarray, np.ndarray]],
                   logger: Optional[Callable[[str], None]] = None,
                   scales: Tuple[float, ...] = (0.9, 1.0, 1.1)) -> Tuple[Optional[int], float]:
    best_code: Optional[int] = None
    best_score = -1.0
    for code, (tpl_gray, tpl_mask) in templates.items():
        for s in scales:
            th = max(12, int(tpl_gray.shape[0] * s))
            tw = max(12, int(tpl_gray.shape[1] * s))
            g = cv2.resize(tpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
            m = cv2.resize(tpl_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            sc = _masked_ncc(norm_gray, g, m)
            if sc > best_score:
                best_score = sc
                best_code = code
    if logger:
        logger(f"Treasure best: code={best_code}, score={best_score:.3f}")
    if best_score < 0.58:
        return None, best_score
    return best_code, best_score

# === Constructs ===

def _nms_peaks(peaks: List[Tuple[int, int, float]], radius: int = 16) -> List[Tuple[int, int, float]]:
    peaks = sorted(peaks, key=lambda x: x[2], reverse=True)
    kept: List[Tuple[int, int, float]] = []
    for x, y, s in peaks:
        if all((x - kx) ** 2 + (y - ky) ** 2 > radius * radius for kx, ky, _ in kept):
            kept.append((x, y, s))
    return kept


def _topk_from_response(res: np.ndarray, k: int = 4) -> List[Tuple[int, int, float]]:
    peaks: List[Tuple[int, int, float]] = []
    if res is None or res.size == 0:
        return peaks
    res = res.copy()
    for _ in range(k):
        minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(res)
        if maxVal <= 0:
            break
        x, y = maxLoc
        peaks.append((int(x), int(y), float(maxVal)))
        cv2.circle(res, (x, y), 12, (0,), -1)
    return peaks


def _load_construct_templates(root: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    icon_dir = root / 'data' / 'icons' / 'construct'
    templates: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if not icon_dir.exists():
        return templates
    for p in icon_dir.iterdir():
        m = re.match(r'(\d+)\.png$', p.name)
        if not m:
            continue
        fam = int(m.group(1))  # 30,32,..
        gray, mask = _load_png_rgba(p)
        if gray is None or mask is None:
            continue
        templates[fam] = (gray, mask)
    return templates


def _detect_constructs_with_peaks(norm_gray: np.ndarray,
                                  templates: Dict[int, Tuple[np.ndarray, np.ndarray]],
                                  allow_fams: Set[int],
                                  logger: Optional[Callable[[str], None]] = None,
                                  scales: Tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
                                  nms_radius: int = 10,
                                  topk_per_scale: int = 4,
                                  final_topk: int = 8) -> Dict[int, List[Tuple[int, int, float]]]:
    """对构造体家族模板进行全图匹配并返回每个家族的峰值坐标列表。

    设计原因：位置一致性评分需要峰值坐标与分数，不能只返回“命中家族列表”。

    参数:
    - norm_gray: 归一化灰度图（COORD_BASE_SIZE x COORD_BASE_SIZE）。
    - templates: 家族模板与掩码。
    - allow_fams: 允许参与检测的家族集合；为空集表示全部家族。
    - scales: 多尺度匹配比例。
    - nms_radius: 非极大值抑制半径。
    - topk_per_scale: 每个尺度提取的峰值上限。
    - final_topk: NMS 后保留的最终峰值上限。
    """
    fam_to_peaks: Dict[int, List[Tuple[int, int, float]]] = {}
    h, w = norm_gray.shape[:2]
    for fam, (g, m) in templates.items():
        if allow_fams and fam not in allow_fams:
            continue
        best_peaks: List[Tuple[int, int, float]] = []
        for s in scales:
            th = max(12, int(g.shape[0] * s))
            tw = max(12, int(g.shape[1] * s))
            gg = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
            if h < th or w < tw:
                continue
            try:
                res = cv2.matchTemplate(norm_gray, gg, cv2.TM_CCORR_NORMED, mask=mm)
            except Exception:
                continue
            peaks = _topk_from_response(res, k=topk_per_scale)
            best_peaks.extend(peaks)
        kept = _nms_peaks(best_peaks, radius=nms_radius)[:final_topk]
        if kept:
            fam_to_peaks[fam] = kept
            if logger:
                logger(f"Construct family {fam} peaks (with coords): {[(x,y,round(s,3)) for x,y,s in kept]}")
    return fam_to_peaks

def _detect_constructs(norm_gray: np.ndarray,
                        templates: Dict[int, Tuple[np.ndarray, np.ndarray]],
                        allow_fams: Set[int],
                        logger: Optional[Callable[[str], None]] = None,
                        scales: Tuple[float, ...] = (0.95, 1.0, 1.05)) -> List[int]:
    hits: List[int] = []
    h, w = norm_gray.shape[:2]
    for fam, (g, m) in templates.items():
        if allow_fams and fam not in allow_fams:
            continue
        best_peaks: List[Tuple[int, int, float]] = []
        for s in scales:
            th = max(12, int(g.shape[0] * s))
            tw = max(12, int(g.shape[1] * s))
            gg = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
            if h < th or w < tw:
                continue
            try:
                res = cv2.matchTemplate(norm_gray, gg, cv2.TM_CCORR_NORMED, mask=mm)
            except Exception:
                continue
            peaks = _topk_from_response(res, k=3)
            best_peaks.extend(peaks)
        kept = _nms_peaks(best_peaks, radius=18)[:2]
        if kept:
            hits.append(fam)
            if logger:
                logger(f"Construct family {fam} peaks: {[(x,y,round(s,3)) for x,y,s in kept]}")
    return hits


def _load_construct_families(root: Path) -> Dict[int, Set[int]]:
    path = root / 'data' / 'csv' / 'constructs.csv'
    fam_map: Dict[int, Set[int]] = {}
    if not path.exists():
        return fam_map
    with path.open('r', encoding='utf-8') as f:
        rd = csv.reader(f)
        for row in rd:
            if not row:
                continue
            try:
                code = int(row[0])  # 30xx
            except Exception:
                continue
            fam = code // 100
            fam_map.setdefault(fam, set()).add(code)
    return fam_map

# === 条件/flag ===

def _load_condition_icons(root: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    cond_dir = root / 'data' / 'icons' / 'condition'
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    if not cond_dir.exists():
        return out
    for p in cond_dir.iterdir():
        if not p.name.endswith('.png'):
            continue
        g, m = _load_png_rgba(p)
        if g is not None and m is not None:
            out.append((g, m))
    return out

# === 锚点窗口 ===

def _anchor_roi(norm_gray: np.ndarray, center: Tuple[float, float], win: int) -> np.ndarray:
    cx, cy = int(center[0]), int(center[1])
    x0 = max(0, cx - win // 2)
    y0 = max(0, cy - win // 2)
    x1 = min(COORD_BASE_SIZE, x0 + win)
    y1 = min(COORD_BASE_SIZE, y0 + win)
    return norm_gray[y0:y1, x0:x1]

# === 主打分 ===

def score_rows_by_patterns(root: Path,
                           norm_gray: np.ndarray,
                           map_name: str,
                           pdb: PatternDB,
                           logger: Optional[Callable[[str], None]] = None) -> Tuple[Optional[Dict[str, int]], int, Dict[str, object]]:
    rows = pdb.all_rows()
    if not rows:
        if logger:
            logger("map_patterns.csv not loaded")
        return None, 0, {}
    if logger:
        logger(f"Pattern rows loaded: {len(rows)}")

    # 读取配置阈值与窗口
    cfg = AppConfig(root)
    cfg.load()
    tol = int(cfg.get('earth_shifting_error_threshold', 50))
    # 支持通过配置提供多个锚点阈值（与原版一致：多档尝试，取最大匹配）
    # 例如 anchor_thresholds: [0.75, 0.7]
    th_list = cfg.get('anchor_thresholds', [0.75]) or [0.75]
    if not isinstance(th_list, (list, tuple)):
        th_list = [float(th_list)]
    anchor_win = max(48, min(128, 64 + tol // 2))
    if logger:
        logger(f"Anchor window={anchor_win}, thresh_list={[round(float(t),3) for t in th_list]}")

    # used_fams 收敛
    used_fams: Set[int] = set()
    for r in rows:
        for key in ('Event_30*0', 'EvPat_30**'):
            v = r.get(key)
            if isinstance(v, int) and v != 0:
                used_fams.add(v // 100)

    # Treasure
    t_code, t_score = (None, -1.0)
    tre_tpl = _load_treasure_templates(root)
    if tre_tpl:
        t_code, t_score = _best_treasure(norm_gray, tre_tpl, logger)

    # Constructs（家族）
    # 允许通过配置控制搜索范围：construct_search = 'used' | 'all'
    search_mode = str((cfg.get('construct_search') or 'used')).lower()
    cons_tpl = _load_construct_templates(root)
    fam_to_codes = _load_construct_families(root)
    cons_cats: List[int] = []
    fam_to_peaks: Dict[int, List[Tuple[int, int, float]]] = {}
    if cons_tpl:
        allow_fams = set() if search_mode == 'all' else used_fams
        # 家族列表（存在性）
        cons_cats = _detect_constructs(norm_gray, cons_tpl, allow_fams, logger)
        # 家族峰值（用于位置一致性）
        cfg_ap = AppConfig(root)
        cfg_ap.load()
        cfg_nms = int(cfg_ap.get('construct_nms_radius', 10))
        cfg_topk = int(cfg_ap.get('construct_topk', 8))
        fam_to_peaks = _detect_constructs_with_peaks(
            norm_gray, cons_tpl, allow_fams, logger,
            scales=(0.90, 0.95, 1.0, 1.05, 1.10), nms_radius=cfg_nms,
            topk_per_scale=4, final_topk=cfg_topk
        )
        if logger:
            logger(f"Construct search mode={search_mode}, used_fams={sorted(list(used_fams))[:6]}...")

    # Event/Rot/Condition
    ev_g, ev_m = _load_png_rgba(root / 'data' / 'icons' / 'event.png')
    rr_g, rr_m = _load_png_rgba(root / 'data' / 'icons' / 'rot_rew.png')
    ev_ok = False
    rr_ok = False
    if ev_g is not None and ev_m is not None:
        ev_ok, _ = _detect_icon_presence(norm_gray, ev_g, ev_m, logger=None)
    if rr_g is not None and rr_m is not None:
        rr_ok, _ = _detect_icon_presence(norm_gray, rr_g, rr_m, logger=None)
    cond_icons = _load_condition_icons(root)
    cond_hits = 0
    for g, m in cond_icons:
        ok, _ = _detect_icon_presence(norm_gray, g, m, logger=None)
        if ok:
            cond_hits += 1
    cond_ok = cond_hits > 0
    if logger:
        logger(f"Flags: event={ev_ok}, condition_hits={cond_hits}, rot_rew={rr_ok}")

    # 锚点模板（占位）
    boss1_g, boss1_m = _load_png_rgba(root / 'data' / 'icons' / 'boss1.png')
    boss2_g, boss2_m = _load_png_rgba(root / 'data' / 'icons' / 'boss2.png')
    start_g, start_m = _load_png_rgba(root / 'data' / 'icons' / 'carriage.png')

    def _anchor_hit(pid: int, icons: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]) -> Tuple[bool, float]:
        if not isinstance(pid, int) or pid == 0:
            return False, 0.0
        pos = pdb.get_position(pid)
        if not pos:
            return False, 0.0
        roi = _anchor_roi(norm_gray, pos, win=anchor_win)
        best = -1.0
        for g, m in icons:
            if g is None or m is None:
                continue
            sc = _masked_ncc(roi, g, m)
            if sc > best:
                best = sc
            for th in th_list:
                if sc >= float(th):
                    return True, float(sc)
        return False, float(max(best, 0.0))

    best_row: Optional[Dict[str, int]] = None
    best_score = -999
    # 锚点权重（全局一次性读取）
    wcfg = cfg.get('anchor_weights', {}) or {}
    w_start = int(wcfg.get('start', 3))
    w_day1 = int(wcfg.get('day1', 3))
    w_day2 = int(wcfg.get('day2', 3))

    # 位置一致性参数
    cfg2 = AppConfig(root)
    cfg2.load()
    pos_sigma = float(cfg2.get('construct_pos_sigma', 24))
    pos_max_dist = float(cfg2.get('construct_pos_max_dist', 56))
    w_pos = float(cfg2.get('construct_weight_position', 2))
    # 先验字典（可选）
    prior_path = Path(root) / 'data' / 'prior' / 'construct_positions.json'
    prior: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    if prior_path.exists():
        try:
            with prior_path.open('r', encoding='utf-8') as f:
                prior = json.load(f)
            if logger:
                logger(f"Construct prior loaded: {prior_path.as_posix()}")
        except Exception:
            prior = {}

    for row in rows:
        score = 0
        # Treasure
        seed_t = row.get('Treasure_800') or row.get('treasure_800') or row.get('Treasure800')
        if isinstance(seed_t, int) and t_code is not None:
            if seed_t == t_code:
                score += 3
            elif (seed_t // 10) == (t_code // 10):
                score += 2
            elif (seed_t // 100) == (t_code // 100):
                score += 1
        # Event 30xx（家族+具体）
        for key in ('Event_30*0', 'EvPat_30**'):
            sval = row.get(key)
            if isinstance(sval, int) and sval != 0:
                fam = sval // 100
                if fam in cons_cats:
                    score += 1
                    fam_codes = fam_to_codes.get(fam, set())
                    if sval in fam_codes:
                        score += 1
                else:
                    score -= 1
        # Flags
        for key in ('EventFlag', 'EvPatFlag'):
            sval = row.get(key)
            if isinstance(sval, int) and sval != 0:
                if ev_ok or cond_ok:
                    score += 1
            elif isinstance(sval, int) and sval == 0:
                if ev_ok or cond_ok:
                    score -= 1
        # RotRew
        sval = row.get('RotRew_500') or row.get('RotRew')
        if isinstance(sval, int) and sval != 0:
            if rr_ok:
                score += 1
        elif isinstance(sval, int) and sval == 0:
            if rr_ok:
                score -= 1
        # 锚点：Start/Day1/Day2，采用分数命中 + 权重加分。
        ok, sc = _anchor_hit(row.get('Start_190'), [(start_g, start_m)])
        if ok:
            score += w_start
        ok, sc = _anchor_hit(row.get('Day1Loc'), [(boss1_g, boss1_m), (boss2_g, boss2_m)])
        if ok:
            score += w_day1
        ok, sc = _anchor_hit(row.get('Day2Loc'), [(boss1_g, boss1_m), (boss2_g, boss2_m)])
        if ok:
            score += w_day2

        # 位置一致性加分（基于家族峰值与先验）
        try:
            sid = int(row.get('id', -1))
        except Exception:
            sid = -1
        if sid >= 0 and fam_to_peaks and prior:
            ps = prior.get(str(sid), {})
            add_pos = 0.0
            for fam, peaks in fam_to_peaks.items():
                prior_list = ps.get(str(fam), [])
                if not prior_list:
                    continue
                # 贪心最近邻匹配
                used = [False] * len(prior_list)
                for x, y, s in peaks:
                    # s 为 NCC 分数，0..1
                    best_d = 1e9
                    best_j = -1
                    for j, pr in enumerate(prior_list):
                        if used[j]:
                            continue
                        dx = x - float(pr.get('x', 0.0))
                        dy = y - float(pr.get('y', 0.0))
                        d = math.hypot(dx, dy)
                        if d < best_d:
                            best_d, best_j = d, j
                    if best_j >= 0 and best_d <= pos_max_dist:
                        used[best_j] = True
                        w = math.exp(- (best_d * best_d) / (2.0 * pos_sigma * pos_sigma))
                        add_pos += w_pos * w * float(max(0.0, min(1.0, s)))
            # 将位置分转换为整数加分
            score += int(round(add_pos))

        if score > best_score:
            best_score, best_row = score, row

    if logger:
        sid = best_row.get('id') if best_row else None
        logger(f"Pattern scoring (rows): best_row_id={sid}, score={best_score}")
        # 对最佳行输出更详细评分细则
        if best_row:
            # 1) 锚点细节
            ok_s, sc_s = _anchor_hit(best_row.get('Start_190'), [(start_g, start_m)])
            ok_d1, sc_d1 = _anchor_hit(best_row.get('Day1Loc'), [(boss1_g, boss1_m), (boss2_g, boss2_m)])
            ok_d2, sc_d2 = _anchor_hit(best_row.get('Day2Loc'), [(boss1_g, boss1_m), (boss2_g, boss2_m)])
            logger(f"Anchors(best): start={{ok:{ok_s},score:{sc_s:.3f}}}, day1={{ok:{ok_d1},score:{sc_d1:.3f}}}, day2={{ok:{ok_d2},score:{sc_d2:.3f}}}")
            # 2) Treasure 细节
            logger(f"Treasure(best): predict_code={t_code}, score={t_score:.3f}")
            # 3) 构造体家族命中与峰值摘要
            if cons_cats:
                logger(f"Construct families(hit): {sorted(cons_cats)}")
            if fam_to_peaks:
                sample = {fam: [(x, y, round(s, 3)) for x, y, s in lst[:2]] for fam, lst in fam_to_peaks.items()}
                logger(f"Construct peaks(sample top2 per fam): {sample}")
            # 4) 位置一致性（与先验）
            try:
                sid_i = int(sid) if isinstance(sid, (int, str)) else -1
            except Exception:
                sid_i = -1
            if sid_i >= 0 and fam_to_peaks and prior:
                ps = prior.get(str(sid_i), {})
                pos_sigma = float(cfg2.get('construct_pos_sigma', 24))
                pos_max_dist = float(cfg2.get('construct_pos_max_dist', 56))
                w_pos = float(cfg2.get('construct_weight_position', 2))
                fam_report = {}
                total_add = 0.0
                for fam, peaks in fam_to_peaks.items():
                    prior_list = ps.get(str(fam), [])
                    if not prior_list:
                        continue
                    used = [False] * len(prior_list)
                    matches = []
                    add_local = 0.0
                    for x, y, s in peaks:
                        best_d = 1e9
                        best_j = -1
                        for j, pr in enumerate(prior_list):
                            if used[j]:
                                continue
                            dx = x - float(pr.get('x', 0.0))
                            dy = y - float(pr.get('y', 0.0))
                            d = math.hypot(dx, dy)
                            if d < best_d:
                                best_d, best_j = d, j
                        if best_j >= 0 and best_d <= pos_max_dist:
                            used[best_j] = True
                            w = math.exp(- (best_d * best_d) / (2.0 * pos_sigma * pos_sigma))
                            c = w_pos * w * float(max(0.0, min(1.0, s)))
                            add_local += c
                            matches.append({"d": round(best_d, 1), "contrib": round(c, 2)})
                    if matches:
                        fam_report[str(fam)] = {"matches": matches, "add": round(add_local, 2)}
                        total_add += add_local
                if fam_report:
                    logger(f"Construct position consistency: add={round(total_add,2)}, detail={fam_report}")
    evidence = {
        "treasure_best": t_code,
        "construct_families": cons_cats,
        "flag_event": ev_ok,
        "flag_condition_hits": cond_hits,
        "rot_rew_present": rr_ok,
        "anchor_window": anchor_win,
        "anchor_thresholds": [float(t) for t in th_list],
    }
    return best_row, best_score, evidence


def _detect_icon_presence(norm_gray: np.ndarray,
                          icon_gray: np.ndarray,
                          icon_mask: np.ndarray,
                          logger: Optional[Callable[[str], None]] = None,
                          scales: Tuple[float, ...] = (0.9, 1.0, 1.1),
                          th: float = 0.62) -> Tuple[bool, float]:
    """带掩码小图标的存在性检测：多尺度匹配取最大分，返回是否命中与分数。"""
    best = -1.0
    for s in scales:
        thh = max(12, int(icon_gray.shape[0] * s))
        tww = max(12, int(icon_gray.shape[1] * s))
        g = cv2.resize(icon_gray, (tww, thh), interpolation=cv2.INTER_AREA)
        m = cv2.resize(icon_mask, (tww, thh), interpolation=cv2.INTER_NEAREST)
        sc = _masked_ncc(norm_gray, g, m)
        if sc > best:
            best = sc
    ok = best >= th
    if logger:
        logger(f"Icon presence: score={best:.3f}, ok={ok}")
    return ok, best
