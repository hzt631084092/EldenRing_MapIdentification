from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Iterable
import csv

from .data import NIGHTLORDS


# 支持的图标类别（CSV 的 pattern 字段中若不是这些则忽略）
SUPPORTED_PATTERNS = {
    'fortress', 'ruin', 'camp', 'cathedral', 'mage_tower', 'flask'
}


def _nightlord_chunk_ids(nightlord: str | None) -> Iterable[int]:
    """按夜王收敛候选的 mapID（0..319）。Unknown 或 None 表示全量。

    JSDoc3:
    @param {str|None} nightlord 夜王名（见 data.NIGHTLORDS），Unknown 或 None 表示不过滤
    @return {Iterable[int]} 候选 mapID 序列
    """
    if not nightlord or nightlord == 'Unknown':
        return range(0, 320)
    try:
        idx = NIGHTLORDS.index(nightlord)
    except ValueError:
        return range(0, 320)
    # 仅前 8 位有效（最后一位 Unknown 不对应 chunk）
    if idx >= 8:
        return range(0, 320)
    start = idx * 40
    return range(start, start + 40)


def _special_offsets(special: str | None) -> List[int]:
    """返回一个 40 张 chunk 内允许的局部索引列表（0..39）。

    规则：
    - Default: 0..19
    - Mountaintop: 20..24
    - Crater: 25..29
    - Rotted Woods: 30..34
    - Noklateo: 35..39
    - None: 不做约束 -> 0..39
    """
    if not special:
        return list(range(0, 40))
    if special == 'Default':
        return list(range(0, 20))
    mapping = {
        'Mountaintop': (20, 24),
        'Crater': (25, 29),
        'Rotted Woods': (30, 34),
        'Noklateo': (35, 39),
    }
    seg = mapping.get(special)
    if not seg:
        return list(range(0, 40))
    lo, hi = seg
    return list(range(lo, hi + 1))


def narrow_candidates(nightlord: str | None, special: str | None) -> List[int]:
    """根据夜王与地形缩小候选 mapID 列表。

    - 夜王 Unknown/None -> 不按夜王过滤；否则取该夜王的 40 张。
    - 地形 None -> 不按地形过滤；否则按每 40 张中的局部位置过滤。
    """
    base_ids = list(_nightlord_chunk_ids(nightlord))
    offsets = set(_special_offsets(special))
    result: List[int] = []
    for mid in base_ids:
        if (mid % 40) in offsets:
            result.append(mid)
    return result


def load_constructs_csv(root: Path) -> Dict[int, Dict[str, List[Tuple[float, float]]]]:
    """读取 data/csv/constructs_final.csv，返回 {mapID: {pattern: [(u,v),...]}}。

    - 忽略 pattern='other' 或不在 SUPPORTED_PATTERNS 的记录。
    - 坐标 u,v 期望为 [0,1] 相对坐标（与 UI 输出口径一致）。
    """
    path = Path(root) / 'data' / 'csv' / 'constructs_final.csv'
    table: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
    if not path.exists():
        return table
    with path.open('r', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        for row in rd:
            try:
                # 列名大小写兼容（MAP vs Map；U/V vs u/v）
                rl = { (k.lower() if k is not None else ''): (v if v is not None else '') for k, v in row.items() }
                mid = int(str(rl.get('map', '')).strip())
                pat = str(rl.get('pattern', '')).strip()
                if pat == '' or pat.lower() == 'other' or pat not in SUPPORTED_PATTERNS:
                    continue
                u = float(str(rl.get('u', '')).strip())
                v = float(str(rl.get('v', '')).strip())
            except Exception:
                continue
            table.setdefault(mid, {}).setdefault(pat, []).append((u, v))
    return table


def score_candidates(
    candidates: List[int],
    detections_centers: Dict[str, List[Tuple[float, float]]],
    csv_index: Dict[int, Dict[str, List[Tuple[float, float]]]],
    tol: float = 0.01,
) -> List[Tuple[int, int, Dict[str, List[Tuple[float, float]]]]]:
    """对候选地图按“图标名称+相对坐标”进行打分。

    JSDoc3:
    @param {List[int]} candidates 候选 mapID 列表
    @param {Dict[str, List[(float,float)]}} detections_centers 识别出的图标相对坐标（按图标名分组）
    @param {Dict[int, Dict[str, List[(float,float)]}} csv_index CSV 索引
    @param {float} tol 坐标容差（默认 0.01）
    @return {List[(mapID, score, matched_detail)]} 分数降序的列表，matched_detail 按图标名列出命中的识别坐标

    规则：
    - 每个“识别出的坐标”最多在该地图上 +1 分（与任意一条记录对上即可）。
    - 不做一一配对去重；允许多个识别点命中同一记录。
    - 忽略不在 SUPPORTED_PATTERNS 的类别。
    """
    out: List[Tuple[int, int, Dict[str, List[Tuple[float, float]]]]] = []
    for mid in candidates:
        per_icon = csv_index.get(mid, {})
        score = 0
        matched: Dict[str, List[Tuple[float, float]]] = {}
        for name, centers in detections_centers.items():
            if name not in SUPPORTED_PATTERNS:
                continue
            refs = per_icon.get(name, [])
            if not refs:
                continue
            for (cu, cv) in centers:
                hit = False
                for (ru, rv) in refs:
                    if abs(cu - ru) <= tol and abs(cv - rv) <= tol:
                        hit = True
                        break
                if hit:
                    score += 1
                    matched.setdefault(name, []).append((cu, cv))
        out.append((mid, score, matched))
    # 分数降序；分数相同保持原相对顺序（Python sort 稳定），且允许任意顺序
    out.sort(key=lambda t: t[1], reverse=True)
    return out


