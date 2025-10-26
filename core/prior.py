from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import json
import cv2
import numpy as np

from .data import COORD_BASE_SIZE
from .patterns import _load_construct_templates, _topk_from_response, _nms_peaks


def generate_construct_priors(root: Path,
                              seeds: List[int] | None = None,
                              scales: Tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
                              nms_radius: int = 10,
                              topk_per_scale: int = 4,
                              final_topk: int = 8,
                              crop_margin_ratio: float = 0.02,
                              output_relative: bool = True) -> Path:
	"""生成构造体家族在各种子底图上的位置先验。
	
	JSDoc3:
	@param {Path} root 项目根目录（NEWVERISION）
	@param {List[int]|None} seeds 需要处理的种子编号列表；None 表示目录内全部可用底图
	@param {Tuple[float,...]} scales 模板匹配多尺度比例
	@param {int} nms_radius 非极大值抑制半径
	@param {int} topk_per_scale 每尺度峰值上限
	@param {int} final_topk NMS 后家族最终保留峰值数
	@return {Path} 生成的先验 JSON 路径
	
	设计说明：
	- 以 assets/pattern-zh-CN/{seed}.jpg 为规范底图（768x768），对每个家族模板做匹配，提取前K峰值作为先验位置集合。
	- 生成 JSON: { seed: { family: [{x,y,s}, ...] } }
	"""
	root = Path(root)
	assets = root / 'assets' / 'pattern-zh-CN'
	assert assets.exists(), f"assets missing: {assets}"
	templates = _load_construct_templates(root)
	out_dir = root / 'data' / 'prior'
	out_dir.mkdir(parents=True, exist_ok=True)
	out_path = out_dir / 'construct_positions.json'

	# 选择种子
	seed_list: List[int] = []
	if seeds:
		seed_list = list(seeds)
	else:
		for p in sorted(assets.iterdir()):
			if p.suffix.lower() == '.jpg':
				try:
					n = int(p.stem)
					seed_list.append(n)
				except Exception:
					continue

	prior: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
	for sid in seed_list:
		img_path = assets / f"{sid:03d}.jpg"
		img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
		if img is None:
			continue
		# 去边裁剪：上下左右各去掉 crop_margin_ratio
		h0, w0 = img.shape[:2]
		mx = int(round(w0 * crop_margin_ratio))
		my = int(round(h0 * crop_margin_ratio))
		x0, y0 = mx, my
		x1, y1 = w0 - mx, h0 - my
		img = img[max(0,y0):max(0,y1), max(0,x0):max(0,x1)]
		# 统一到 768 尺寸
		img = cv2.resize(img, (COORD_BASE_SIZE, COORD_BASE_SIZE), interpolation=cv2.INTER_AREA)
		fam_map: Dict[str, List[Dict[str, float]]] = {}
		for fam, (g, m) in templates.items():
			best_peaks: List[Tuple[int, int, float]] = []
			for s in scales:
				th = max(12, int(g.shape[0] * s))
				tw = max(12, int(g.shape[1] * s))
				gg = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
				mm = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
				if img.shape[0] < th or img.shape[1] < tw:
					continue
				try:
					res = cv2.matchTemplate(img, gg, cv2.TM_CCORR_NORMED, mask=mm)
				except Exception:
					continue
				peaks = _topk_from_response(res, k=topk_per_scale)
				best_peaks.extend(peaks)
			kept = _nms_peaks(best_peaks, radius=nms_radius)[:final_topk]
			if kept:
				if output_relative:
					fam_map[str(fam)] = [{"x": float(x)/COORD_BASE_SIZE, "y": float(y)/COORD_BASE_SIZE, "s": float(s)} for x, y, s in kept]
				else:
					fam_map[str(fam)] = [{"x": float(x), "y": float(y), "s": float(s)} for x, y, s in kept]
		prior[str(sid)] = fam_map

	with out_path.open('w', encoding='utf-8') as f:
		json.dump(prior, f, ensure_ascii=False)
	return out_path
