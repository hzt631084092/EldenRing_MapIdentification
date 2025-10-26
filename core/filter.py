from __future__ import annotations
from typing import Dict, List, Optional
from .data import Dataset

POIState = str  # 'dot' | 'church' | 'mage' | 'village' | 'other' | 'unknown'


def filter_seeds(dataset: Dataset,
                 chosen_nightlord: Optional[str],
                 chosen_map: Optional[str],
                 poi_states: Dict[int, POIState],
                 current_pois: List[dict],
                 tolerance: int = 40) -> List[dict]:
    """按夜王/地图与 POI 标注过滤种子。
    - 未开启兴趣点筛选时：poi_states 可空，仅按夜王与地图过滤。
    - 开启兴趣点筛选：遍历所有已标注 POI（非 'dot'），逐一与真实数据比对。
    """
    # 基础过滤
    candidates = dataset.filter_seeds(chosen_nightlord, chosen_map)

    # 无 POI 标注：直接返回基础过滤结果
    if not poi_states or all(state == 'dot' for state in poi_states.values()):
        return candidates

    result: List[dict] = []
    for seed in candidates:
        seed_num = seed.get('seedNumber')
        if seed_num is None:
            continue
        ok = True
        for poi in current_pois:
            poi_id = poi['id']
            user_state = poi_states.get(poi_id, 'dot')
            if user_state == 'dot':
                continue
            real_type = dataset.poi_type_at(int(seed_num), poi['x'], poi['y'], tolerance=tolerance)

            if user_state == 'unknown':
                if real_type in ('church', 'mage', 'village'):
                    ok = False
                    break
            elif user_state == 'church':
                if real_type != 'church':
                    ok = False
                    break
            elif user_state == 'mage':
                if real_type != 'mage':
                    ok = False
                    break
            elif user_state == 'village':
                if real_type != 'village':
                    ok = False
                    break
            elif user_state == 'other':
                if (real_type in ('church', 'mage', 'village')) or (real_type is None):
                    ok = False
                    break
        if ok:
            result.append(seed)
    return result
