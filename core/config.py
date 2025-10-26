from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import yaml


class AppConfig:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._cfg: Dict[str, Any] = {}

    def load(self) -> None:
        p = self.root / 'config.yaml'
        if not p.exists():
            self._cfg = {}
            return
        with p.open('r', encoding='utf-8') as f:
            self._cfg = yaml.safe_load(f) or {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._cfg.get(key, default)

    @property
    def hough_thresholds(self) -> list[int]:
        return list(self._cfg.get('full_map_hough_circle_thres', [150, 200, 250]))

    @property
    def max_memory_mb(self) -> int:
        return int(self._cfg.get('max_memory_mb', 1024))
