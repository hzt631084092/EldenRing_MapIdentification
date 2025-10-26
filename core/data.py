from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json

# -------- 基本常量 --------
CANVAS_SIZE = 900
COORD_BASE_SIZE = 768
ICON_SIZE = 38

NIGHTLORDS = [
    'Gladius', 'Adel', 'Gnoster', 'Maris',
    'Libra', 'Fulghor', 'Caligo', 'Heolstor', 'Unknown'
]

MAPS = [
    'Default', 'Mountaintop', 'Crater', 'Rotted Woods', 'Noklateo'
]

MAP_IMAGES = {
    'Default': 'assets/images/Default-POI.png',
    'Mountaintop': 'assets/images/Mountaintop-POI.png',
    'Crater': 'assets/images/Crater-POI.png',
    'Noklateo': 'assets/images/Noklateo-POI.png',
    'Rotted Woods': 'assets/images/RottedWoods-POI.png',
}

ICON_ASSETS = {
    'church': 'assets/images/church.png',
    'mage': 'assets/images/mage-tower.png',
    'village': 'assets/images/village.png',
}

# 从 data.js 迁移的 POI 坐标（保持一致）
POIS_BY_MAP = {
    'Default': [
        {'id': 1, 'x': 155, 'y': 551},
        {'id': 2, 'x': 350, 'y': 545},
        {'id': 3, 'x': 155, 'y': 436},
        {'id': 4, 'x': 280, 'y': 308},
        {'id': 5, 'x': 165, 'y': 284},
        {'id': 6, 'x': 436, 'y': 620},
        {'id': 7, 'x': 420, 'y': 495},
        {'id': 8, 'x': 620, 'y': 455},
        {'id': 9, 'x': 530, 'y': 285},
        {'id': 10, 'x': 595, 'y': 278},
        {'id': 11, 'x': 410, 'y': 180},
    ],
    'Crater': [
        {'id': 1, 'x': 155, 'y': 551},
        {'id': 2, 'x': 348, 'y': 545},
        {'id': 3, 'x': 155, 'y': 440},
        {'id': 5, 'x': 165, 'y': 284},
        {'id': 6, 'x': 436, 'y': 630},
        {'id': 7, 'x': 420, 'y': 495},
        {'id': 8, 'x': 620, 'y': 455},
        {'id': 9, 'x': 530, 'y': 295},
        {'id': 10, 'x': 595, 'y': 278},
    ],
    'Rotted Woods': [
        {'id': 1, 'x': 153, 'y': 557},
        {'id': 2, 'x': 350, 'y': 545},
        {'id': 3, 'x': 155, 'y': 442},
        {'id': 4, 'x': 275, 'y': 315},
        {'id': 5, 'x': 165, 'y': 284},
        {'id': 9, 'x': 530, 'y': 285},
        {'id': 10, 'x': 597, 'y': 285},
        {'id': 11, 'x': 410, 'y': 180},
    ],
    'Mountaintop': [
        {'id': 1, 'x': 155, 'y': 551},
        {'id': 2, 'x': 345, 'y': 547},
        {'id': 3, 'x': 155, 'y': 440},
        {'id': 6, 'x': 436, 'y': 620},
        {'id': 7, 'x': 420, 'y': 495},
        {'id': 8, 'x': 620, 'y': 460},
        {'id': 9, 'x': 530, 'y': 285},
        {'id': 10, 'x': 595, 'y': 278},
        {'id': 11, 'x': 410, 'y': 180},
    ],
    'Noklateo': [
        {'id': 4, 'x': 278, 'y': 308},
        {'id': 5, 'x': 165, 'y': 284},
        {'id': 6, 'x': 436, 'y': 620},
        {'id': 7, 'x': 420, 'y': 495},
        {'id': 8, 'x': 620, 'y': 455},
        {'id': 9, 'x': 530, 'y': 287},
        {'id': 10, 'x': 595, 'y': 278},
        {'id': 11, 'x': 410, 'y': 182},
    ],
}


@dataclass
class POI:
    id: int
    x: int
    y: int


class Dataset:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._data = None

    def load(self) -> None:
        dataset_path = self.root / 'dataset' / 'dataset.json'
        with dataset_path.open('r', encoding='utf-8') as f:
            self._data = json.load(f)

    def all_seeds(self) -> list[dict]:
        if not self._data:
            return []
        seeds = self._data.get('poiDatabase', {}).get('seeds', {})
        return list(seeds.values())

    def filter_seeds(self, nightlord: str | None, map_type: str | None) -> list[dict]:
        seeds = self.all_seeds()
        def ok(seed: dict) -> bool:
            nightlord_ok = (not nightlord) or nightlord == 'Unknown' or seed.get('nightlord') == nightlord
            map_ok = (not map_type) or seed.get('mapType') == map_type
            return nightlord_ok and map_ok
        return [s for s in seeds if ok(s)]

    def get_seed(self, seed_number: int) -> dict | None:
        seeds = self._data.get('poiDatabase', {}).get('seeds', {}) if self._data else {}
        return seeds.get(str(seed_number))

    def poi_type_at(self, seed_number: int, x: int, y: int, tolerance: int = 40) -> str | None:
        seed = self.get_seed(seed_number)
        if not seed:
            return None
        pois = seed.get('pois') or {}
        for poi in pois.values():
            cx = poi.get('coordinates', {}).get('x')
            cy = poi.get('coordinates', {}).get('y')
            if cx is None or cy is None:
                continue
            dx, dy = x - cx, y - cy
            if (dx * dx + dy * dy) ** 0.5 <= tolerance:
                return poi.get('type')
        return None
