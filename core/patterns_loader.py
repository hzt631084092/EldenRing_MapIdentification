from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import csv


class PatternDB:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.rows: List[Dict[str, Any]] = []
        self.positions: Dict[int, Tuple[float, float]] = {}
        self.names: Dict[int, str] = {}

    def load(self) -> None:
        # map_patterns.csv
        mp = self.root / 'data' / 'csv' / 'map_patterns.csv'
        if mp.exists():
            with mp.open('r', encoding='utf-8') as f:
                r = csv.DictReader(f)
                for row in r:
                    norm: Dict[str, Any] = {}
                    for k, v in row.items():
                        if v is None or v == '':
                            norm[k] = 0
                            continue
                        try:
                            norm[k] = int(v)
                        except Exception:
                            norm[k] = v
                    self.rows.append(norm)
        # positions.csv
        pp = self.root / 'data' / 'csv' / 'positions.csv'
        if pp.exists():
            with pp.open('r', encoding='utf-8') as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        pid = int(row['ID'])
                        x = float(row.get('picX', '0') or 0)
                        y = float(row.get('picY', '0') or 0)
                        self.positions[pid] = (x, y)
                    except Exception:
                        continue
        # names.csv（备用）
        np_ = self.root / 'data' / 'csv' / 'names.csv'
        if np_.exists():
            with np_.open('r', encoding='utf-8') as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        nid = int(row['id'])
                        name = (row.get('name') or '').strip()
                        self.names[nid] = name
                    except Exception:
                        continue

    def all_rows(self) -> List[Dict[str, Any]]:
        return self.rows

    def get_position(self, pid: int) -> Optional[Tuple[float, float]]:
        return self.positions.get(pid)

    def name_of(self, nid: int) -> str:
        return self.names.get(nid, '')
