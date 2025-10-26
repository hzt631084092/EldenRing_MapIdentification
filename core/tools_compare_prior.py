from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import sys

try:
    # 包内相对导入
    from .patterns import _load_construct_templates, _topk_from_response, _nms_peaks
except Exception:
    # 脚本直跑回退：将 NEWVERISION 加入 sys.path 后使用绝对导入
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core.patterns import _load_construct_templates, _topk_from_response, _nms_peaks


def detect_construct_peaks_on_image(img_path: Path,
                                    root_dir: Path,
                                    scales=(0.95, 1.0, 1.05),
                                    nms_radius: int = 18,
                                    topk_per_scale: int = 3,
                                    final_topk: int = 3) -> Dict[int, List[Tuple[int, int, float]]]:
	img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
	if img is None:
		raise FileNotFoundError(img_path)
	templates = _load_construct_templates(root_dir)
	h, w = img.shape[:2]
	fam_to_peaks: Dict[int, List[Tuple[int, int, float]]] = {}
	for fam, (g, m) in templates.items():
		best_peaks: List[Tuple[int, int, float]] = []
		for s in scales:
			th = max(12, int(g.shape[0] * s))
			tw = max(12, int(g.shape[1] * s))
			gg = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
			mm = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
			if h < th or w < tw:
				continue
			try:
				res = cv2.matchTemplate(img, gg, cv2.TM_CCORR_NORMED, mask=mm)
			except Exception:
				continue
			peaks = _topk_from_response(res, k=topk_per_scale)
			best_peaks.extend(peaks)
		kept = _nms_peaks(best_peaks, radius=nms_radius)[:final_topk]
		if kept:
			fam_to_peaks[fam] = kept
	return fam_to_peaks


def main():
	root_dir = Path(__file__).resolve().parents[1]  # NEWVERISION
	p1 = root_dir / 'outputs' / 'test' / 'map75_fix.jpg'
	p2 = root_dir / 'outputs' / 'test' / 'map75_test.png'
	peaks1 = detect_construct_peaks_on_image(p1, root_dir)
	peaks2 = detect_construct_peaks_on_image(p2, root_dir)

	def fmt(d: Dict[int, List[Tuple[int,int,float]]]):
		return {fam: [(int(x), int(y), round(s,3)) for x,y,s in lst] for fam, lst in d.items()}
	print('Image1(map75_fix) peaks:', fmt(peaks1))
	print('Image2(map75_test) peaks:', fmt(peaks2))

	# 归一化到相对坐标(0..1)
	img1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
	img2 = cv2.imread(str(p2), cv2.IMREAD_GRAYSCALE)
	h1, w1 = img1.shape[:2]
	h2, w2 = img2.shape[:2]

	def normalize(peaks: Dict[int, List[Tuple[int,int,float]]], w: int, h: int):
		out: Dict[int, List[Tuple[float, float, float]]] = {}
		for fam, lst in peaks.items():
			out[fam] = [(x/float(w), y/float(h), s) for x,y,s in lst]
		return out

	n1 = normalize(peaks1, w1, h1)
	n2 = normalize(peaks2, w2, h2)
	def fmt_rel(d: Dict[int, List[Tuple[float,float,float]]]):
		return {fam: [(round(x,4), round(y,4), round(s,3)) for x,y,s in lst] for fam, lst in d.items()}
	print(f"Image1 size: {w1}x{h1}")
	print(f"Image2 size: {w2}x{h2}")
	print('Image1(map75_fix) peaks(rel):', fmt_rel(n1))
	print('Image2(map75_test) peaks(rel):', fmt_rel(n2))

	# 简单差异对比：同家族按分数排序配对，输出前K的dx/dy
	compare_report = {}
	for fam in sorted(set(n1.keys()) & set(n2.keys())):
		l1 = sorted(n1[fam], key=lambda t: t[2], reverse=True)
		l2 = sorted(n2[fam], key=lambda t: t[2], reverse=True)
		k = min(len(l1), len(l2), 3)
		pairs = []
		for i in range(k):
			x1, y1, s1 = l1[i]
			x2, y2, s2 = l2[i]
			dx = x2 - x1
			dy = y2 - y1
			pairs.append({
				"idx": i,
				"l1": (round(x1,4), round(y1,4), round(s1,3)),
				"l2": (round(x2,4), round(y2,4), round(s2,3)),
				"dx": round(dx,4),
				"dy": round(dy,4),
			})
		compare_report[fam] = pairs
	print('Relative diff (pairwise top3 per family):', compare_report)
	# 若两者坐标有比例差异，可据此推断是否需要统一缩放/去边


if __name__ == '__main__':
	main()
