from __future__ import annotations
from PyQt6 import QtWidgets, QtGui, QtCore
from pathlib import Path
from typing import Dict, List, Tuple
import psutil
import sys
import cv2

# 兼容直接运行本文件的场景：将项目根目录加入 sys.path，确保可导入 core/*
try:
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
except Exception:
    pass
from core.data import NIGHTLORDS, MAPS, MAP_IMAGES, POIS_BY_MAP, CANVAS_SIZE, ICON_SIZE, ICON_ASSETS
from core.data import Dataset
from core.filter import filter_seeds
from core.cv import POIRecognizer
from core.template import prepare_clean_template_square, build_diff_mask, visualize_and_save, get_mask_params
from core.template import match_icons_full_then_filter
from core.config import AppConfig
from core.special_map import judge_special_map_from_image
from core.nightking import recognize_nightking_from_image
from core.ranker import narrow_candidates, load_constructs_csv, score_candidates
from core.special_map import _standardize_608x632 as _sp_standardize_608x632, _extract_regions as _sp_extract_regions, _load_or_build_template_hist as _sp_load_tpl_hist, _hsv_hist as _sp_hsv_hist
try:
    from core.example import detect_map_frame_cfg  # 方框检测（关键）
except Exception:
    def detect_map_frame_cfg(root, img_bgr, logger=None):
        if logger:
            logger("[frame] detect_map_frame_cfg not available")
        return None, None


class MapCanvas(QtWidgets.QLabel):
    poiClicked = QtCore.pyqtSignal(int, QtCore.QPoint)

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.setFixedSize(CANVAS_SIZE, CANVAS_SIZE)
        self.current_map = None
        self.current_pois = []
        self.poi_states: Dict[int, str] = {}
        self.bg_pixmap: QtGui.QPixmap | None = None
        self.seed_pixmap: QtGui.QPixmap | None = None  # 覆盖显示的种子大图
        self.icons: Dict[str, QtGui.QPixmap] = {}
        self._load_icons()
        self.setMouseTracking(True)

    def _load_icons(self):
        for k, rel in ICON_ASSETS.items():
            p = (self.root / rel)
            pm = QtGui.QPixmap(str(p))
            if not pm.isNull():
                self.icons[k] = pm

    def set_map(self, map_name: str):
        self.current_map = map_name
        self.current_pois = POIS_BY_MAP.get(map_name, [])
        self.poi_states = {p['id']: 'dot' for p in self.current_pois}
        self._load_bg(map_name)
        self.clear_seed_image()
        self.update()

    def set_poi_states(self, states: Dict[int, str]):
        for pid, st in states.items():
            if pid in self.poi_states:
                self.poi_states[pid] = st
        self.update()

    def _load_bg(self, map_name: str):
        rel = MAP_IMAGES.get(map_name)
        if not rel:
            self.bg_pixmap = None
            return
        pm = QtGui.QPixmap(str(self.root / rel))
        if pm.isNull():
            self.bg_pixmap = None
        else:
            self.bg_pixmap = pm.scaled(self.size(), QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
                                       QtCore.Qt.TransformationMode.SmoothTransformation)

    def set_seed_image(self, seed_path: Path):
        pm = QtGui.QPixmap(str(seed_path))
        if pm.isNull():
            self.seed_pixmap = None
        else:
            self.seed_pixmap = pm.scaled(self.size(), QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
                                         QtCore.Qt.TransformationMode.SmoothTransformation)
        self.update()

    def clear_seed_image(self):
        self.seed_pixmap = None
        self.update()

    def mousePressEvent(self, ev: QtGui.QMouseEvent) -> None:
        if ev.button() == QtCore.Qt.MouseButton.LeftButton and self.seed_pixmap is None:
            pos = ev.position().toPoint()
            pid = self._hit_test(pos)
            if pid is not None:
                self.poiClicked.emit(pid, pos)

    def _hit_test(self, pt: QtCore.QPoint):
        r = ICON_SIZE // 2
        sx = self.width() / 768
        sy = self.height() / 768
        for p in self.current_pois:
            cx = int(p['x'] * sx)
            cy = int(p['y'] * sy)
            if (pt.x() - cx) ** 2 + (pt.y() - cy) ** 2 <= r * r:
                return p['id']
        return None

    def paintEvent(self, ev: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QtGui.QColor('#2b2b2b'))

        # 优先显示种子大图覆盖
        if self.seed_pixmap is not None:
            painter.drawPixmap(0, 0, self.seed_pixmap)
            painter.end()
            return

        # 否则显示底图 + POI
        if self.bg_pixmap:
            painter.drawPixmap(0, 0, self.bg_pixmap)

        sx = self.width() / 768
        sy = self.height() / 768
        for p in self.current_pois:
            state = self.poi_states.get(p['id'], 'dot')
            cx = int(p['x'] * sx)
            cy = int(p['y'] * sy)
            if state in ('church', 'mage', 'village') and state in self.icons:
                pm = self.icons[state]
                size = int(ICON_SIZE * (sx + sy) / 2)
                if size < 12:
                    size = 12
                icon = pm.scaled(size, size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                  QtCore.Qt.TransformationMode.SmoothTransformation)
                painter.drawPixmap(cx - icon.width() // 2, cy - icon.height() // 2, icon)
            elif state == 'other':
                pen = QtGui.QPen(QtGui.QColor('#000000'))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.setBrush(QtGui.QBrush(QtGui.QColor('#9e9e9e')))
                painter.drawRect(cx - 8, cy - 8, 16, 16)
            elif state == 'unknown':
                pen = QtGui.QPen(QtGui.QColor('#000000'))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.setBrush(QtGui.QBrush(QtGui.QColor('#808080')))
                painter.drawEllipse(QtCore.QPoint(cx, cy), 10, 10)
            else:  # dot
                pen = QtGui.QPen(QtGui.QColor('#000000'))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.setBrush(QtGui.QBrush(QtGui.QColor('#ff8c00')))
                painter.drawEllipse(QtCore.QPoint(cx, cy), 10, 10)

        painter.end()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, root: Path):
        super().__init__()
        self.root = Path(root)
        self.setWindowTitle('Nightreign 地图筛选（本地版）')
        self.resize(1280, 900)

        # 配置
        self.app_cfg = AppConfig(self.root)
        self.app_cfg.load()

        # 数据
        self.dataset = Dataset(self.root)
        self.dataset.load()
        self.poi_filter_enabled = False
        self.chosen_nightlord: str | None = None
        self.chosen_map: str | None = None
        self.recognizer = POIRecognizer(self.root)
        # 语言：默认中文
        self._lang = 'zh'
        self._init_translations()

        # UI
        self._build_ui()

    def _build_ui(self):
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        main_layout = QtWidgets.QHBoxLayout(cw)

        # 左侧：控制区 + 结果分页
        left_container = QtWidgets.QTabWidget()
        self.left_tabs = left_container
        left_container.setTabPosition(QtWidgets.QTabWidget.TabPosition.North)
        main_layout.addWidget(left_container, 0)

        # 交互页
        interact_page = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(interact_page)
        self.idx_interact = left_container.addTab(interact_page, '交互')

        # 夜王选择
        group_n = QtWidgets.QGroupBox('夜王')
        self.group_n = group_n
        gl = QtWidgets.QGridLayout(group_n)
        self.nightlord_buttons: Dict[str, QtWidgets.QPushButton] = {}
        for i, n in enumerate(NIGHTLORDS[:-1]):
            btn = QtWidgets.QPushButton(self._tr_nightlord(n))
            btn.clicked.connect(lambda _, x=n: self._select_nightlord(x))
            gl.addWidget(btn, i // 4, i % 4)
            self.nightlord_buttons[n] = btn
        left.addWidget(group_n)

        # 地图选择
        group_m = QtWidgets.QGroupBox('特殊地形')
        self.group_m = group_m
        gm = QtWidgets.QGridLayout(group_m)
        self.map_buttons: Dict[str, QtWidgets.QPushButton] = {}
        for i, m in enumerate(MAPS):
            btn = QtWidgets.QPushButton(self._tr_map(m))
            btn.clicked.connect(lambda _, x=m: self._select_map(x))
            gm.addWidget(btn, i // 3, i % 3)
            self.map_buttons[m] = btn
        left.addWidget(group_m)

        # 开关/操作
        self.btn_toggle = QtWidgets.QPushButton('兴趣点筛选：关闭')
        self.btn_toggle.clicked.connect(self._toggle_poi)
        self.btn_reset = QtWidgets.QPushButton('重置')
        self.btn_reset.clicked.connect(self._reset)
        self.btn_upload = QtWidgets.QPushButton('上传截图并识别')
        self.btn_upload.clicked.connect(self._upload_and_recognize)
        # Full logs and visuals（是否输出完整日志与效果图）
        self.cb_full_logs = QtWidgets.QCheckBox('Full logs and visuals')
        self.cb_full_logs.setChecked(False)
        # 语言切换（中文/English）
        lang_layout = QtWidgets.QHBoxLayout()
        self.lbl_lang = QtWidgets.QLabel('语言')
        self.cmb_lang = QtWidgets.QComboBox()
        self.cmb_lang.addItem('中文', userData='zh')
        self.cmb_lang.addItem('English', userData='en')
        self.cmb_lang.currentIndexChanged.connect(self._switch_language)
        lang_layout.addWidget(self.lbl_lang)
        lang_layout.addWidget(self.cmb_lang)
        left.addWidget(self.btn_toggle)
        left.addWidget(self.btn_upload)
        left.addWidget(self.btn_reset)
        left.addWidget(self.cb_full_logs)
        left.addLayout(lang_layout)

        # 候选列表
        self.seed_list = QtWidgets.QListWidget()
        self.seed_list.itemClicked.connect(self._on_seed_clicked)
        self.lbl_candidates = QtWidgets.QLabel('可能的地图种子')
        left.addWidget(self.lbl_candidates)
        left.addWidget(self.seed_list, 1)
        # 复制当前展示地图
        self.btn_copy = QtWidgets.QPushButton('复制选中的地图')
        self.btn_copy.clicked.connect(self._copy_current_display)
        left.addWidget(self.btn_copy)

        # 日志页
        self.log_edit = QtWidgets.QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setStyleSheet('background:#111;color:#9bdaf1;font-family:Consolas,monospace;font-size:12px;')
        self.idx_logs = left_container.addTab(self.log_edit, '日志')

        # 右侧：画布
        right = QtWidgets.QVBoxLayout()
        main_layout.addLayout(right, 1)
        self.canvas = MapCanvas(self.root)
        self.canvas.poiClicked.connect(self._on_poi_clicked)
        right.addWidget(self.canvas, 1)

        self.hint_label = QtWidgets.QLabel('提示：点击候选种子后，右侧画布将覆盖显示对应地图。日志页可查看识别细节。')
        self.hint_label.setStyleSheet('color: #888;')
        right.addWidget(self.hint_label)

        # 后台线程占位
        self._work_thread: QtCore.QThread | None = None
        self._worker: _RecognizeWorker | None = None

    # --- 语言翻译 ---
    def _init_translations(self):
        # 夜王中文映射
        self._nightlord_zh = {
            'Gladius': '三头野兽',
            'Adel': '碎身巨颚',
            'Gnoster': '慧心虫',
            'Maris': '征兆',
            'Libra': '平衡律法的魔物',
            'Fulghor': '暗中飞驰的猎人',
            'Caligo': '雾中裂缝',
            'Heolstor': '黑夜化形者',
            'Unknown': '未知',
        }
        # 地形中文映射
        self._map_zh = {
            'Default': '普通',
            'Mountaintop': '雪山',
            'Crater': '火山',
            'Rotted Woods': '腐败林',
            'Noklateo': '隐城',
        }
        # 反向映射（用于刷新按钮文本）
        self._nightlord_en = {k: k for k in self._nightlord_zh}
        self._map_en = {k: k for k in self._map_zh}

    def _tr_nightlord(self, name: str) -> str:
        if self._lang == 'zh':
            return self._nightlord_zh.get(name, name)
        return self._nightlord_en.get(name, name)

    def _tr_map(self, name: str) -> str:
        if self._lang == 'zh':
            return self._map_zh.get(name, name)
        return self._map_en.get(name, name)

    def _switch_language(self):
        lang = self.cmb_lang.currentData() or 'zh'
        self._lang = lang
        # 动态切换 UI 文案
        if lang == 'zh':
            self.setWindowTitle('Nightreign 地图筛选（本地版）')
            self.btn_toggle.setText('兴趣点筛选：开启' if self.poi_filter_enabled else '兴趣点筛选：关闭')
            self.btn_reset.setText('重置')
            self.btn_upload.setText('上传截图并识别')
            self.cb_full_logs.setText('完整日志与效果图')
            self.lbl_lang.setText('语言')
            self.lbl_candidates.setText('可能的地图种子')
            self.btn_copy.setText('复制选中的地图')
            self.hint_label.setText('提示：点击候选种子后，右侧画布将覆盖显示对应地图。日志页可查看识别细节。')
        else:
            self.setWindowTitle('Nightreign Map Filter (Local)')
            self.btn_toggle.setText('POI Filter: ON' if self.poi_filter_enabled else 'POI Filter: OFF')
            self.btn_reset.setText('Reset')
            self.btn_upload.setText('Upload and Recognize')
            self.cb_full_logs.setText('Full logs and visuals')
            self.lbl_lang.setText('Language')
            self.lbl_candidates.setText('Candidates')
            self.btn_copy.setText('Copy selected map')
            self.hint_label.setText('Tip: Click a candidate to overlay its map on the right. See logs for details.')
        # 刷新 Tab 名称
        self.left_tabs.setTabText(self.idx_interact, '交互' if lang=='zh' else 'Interact')
        self.left_tabs.setTabText(self.idx_logs, '日志' if lang=='zh' else 'Logs')
        # 刷新夜王与地形按钮文本
        self.group_n.setTitle('夜王' if lang=='zh' else 'Nightlord')
        for key, btn in self.nightlord_buttons.items():
            btn.setText(self._tr_nightlord(key))
        self.group_m.setTitle('特殊地形' if lang=='zh' else 'Special Map')
        for key, btn in self.map_buttons.items():
            btn.setText(self._tr_map(key))

    # 日志辅助
    def _log(self, msg: str):
        self.log_edit.appendPlainText(msg)

    # --- 交互 ---
    def _select_nightlord(self, n: str):
        if self.chosen_nightlord == n:
            self.chosen_nightlord = None
        else:
            self.chosen_nightlord = n
        self.canvas.clear_seed_image()
        self._refresh()

    def _select_map(self, m: str):
        if self.chosen_map == m:
            self.chosen_map = None
            self.canvas.current_map = None
            self.canvas.current_pois = []
            self.canvas.poi_states = {}
            self.canvas.clear_seed_image()
            self.canvas.update()
        else:
            self.chosen_map = m
            self.canvas.set_map(m)
        self._refresh()

    def _toggle_poi(self):
        self.poi_filter_enabled = not self.poi_filter_enabled
        self.btn_toggle.setText(f'兴趣点筛选：{"开启" if self.poi_filter_enabled else "关闭"}')
        self.canvas.clear_seed_image()
        self._refresh()

    def _reset(self):
        self.chosen_nightlord = None
        self.chosen_map = None
        self.poi_filter_enabled = False
        self.canvas.current_map = None
        self.canvas.current_pois = []
        self.canvas.poi_states = {}
        self.canvas.clear_seed_image()
        self.canvas.update()
        self.seed_list.clear()

    def _memory_safe_params(self):
        # 简易内存保护：根据当前进程占用与上限，决定 ROI 与尺度数量
        proc = psutil.Process()
        rss_mb = int(proc.memory_info().rss / (1024 * 1024))
        limit_mb = self.app_cfg.max_memory_mb
        # 默认参数
        params = {
            'roi_size': 72,
            'match_scales': (0.9, 1.0, 1.1, 1.15),
            'score_th': 0.53
        }
        # 占用>85% 上限，温和降级（更宽松）
        if rss_mb > int(limit_mb * 0.85):
            params['roi_size'] = 56
            params['match_scales'] = (0.95, 1.0, 1.05)
            params['score_th'] = 0.56
        # 占用>95% 上限，强降级
        if rss_mb > int(limit_mb * 0.95):
            params['roi_size'] = 48
            params['match_scales'] = (1.0,)
            params['score_th'] = 0.58
        return params

    def _upload_and_recognize(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '选择截图', str(self.root), 'Images (*.png *.jpg *.jpeg)')
        if not path:
            return
        # 上传截图：强制重置 UI 状态，忽略手动筛选，始终走识别与打分
        self.canvas.clear_seed_image()
        self.log_edit.clear()
        # 清空列表与 POI 标注，不用管界面上选了什么
        self.seed_list.clear()
        self.poi_filter_enabled = False
        self.btn_toggle.setText('兴趣点筛选：关闭')
        self.canvas.poi_states = {}
        # 不改变 self.chosen_nightlord/self.chosen_map 的显示，但后续识别将忽略它们
        self._log(f"Start recognition: file={path}")

        # 内存自适应参数
        mp = self._memory_safe_params()
        self._log(f"Memory guard: limit={self.app_cfg.max_memory_mb}MB, params={mp}")

        # 在后台线程执行，以避免 UI 卡顿
        if self._work_thread and self._work_thread.isRunning():
            QtWidgets.QMessageBox.information(self, '提示', '后台识别仍在运行，请稍候。')
            return
        self._work_thread = QtCore.QThread(self)
        worker = _RecognizeWorker(self.root,
                                  self.recognizer,
                                  self.dataset,
                                  self.chosen_map,
                                  self.chosen_nightlord,
                                  self.canvas.current_pois,
                                  Path(path),
                                  mp,
                                  bool(self.cb_full_logs.isChecked()))
        worker.moveToThread(self._work_thread)
        worker.progress.connect(self._log)
        worker.finished.connect(self._on_recog_finished)
        worker.finished.connect(self._work_thread.quit)
        self._work_thread.started.connect(worker.run)
        self._work_thread.finished.connect(worker.deleteLater)
        self._work_thread.finished.connect(lambda: self._set_busy(False))
        self._work_thread.finished.connect(lambda: setattr(self, '_worker', None))
        self._worker = worker
        self._set_busy(True)
        self._work_thread.start()

    def _on_poi_clicked(self, poi_id: int, _pos: QtCore.QPoint):
        if not self.poi_filter_enabled:
            return
        menu = QtWidgets.QMenu(self)
        for label in [('教堂','church'), ('法师塔','mage'), ('村落','village'), ('其他','other'), ('未知','unknown'), ('清除','dot')]:
            act = menu.addAction(label[0])
            act.triggered.connect(lambda _, s=label[1]: self._set_poi_state(poi_id, s))
        menu.exec(QtGui.QCursor.pos())

    def _set_poi_state(self, poi_id: int, state: str):
        self.canvas.poi_states[poi_id] = state
        # 修改标注后清除覆盖图，便于继续编辑
        self.canvas.clear_seed_image()
        self.canvas.update()
        self._refresh()

    def _refresh(self):
        # 更新候选
        if not self.chosen_map and not self.chosen_nightlord:
            self.seed_list.clear()
            self.canvas.clear_seed_image()
            return
        poi_states = self.canvas.poi_states if (self.poi_filter_enabled and self.chosen_map) else {}
        seeds = filter_seeds(self.dataset, self.chosen_nightlord, self.chosen_map, poi_states, self.canvas.current_pois)
        self.seed_list.clear()
        for s in sorted(seeds, key=lambda x: int(x.get('seedNumber', 0))):
            self.seed_list.addItem(str(s.get('seedNumber')))
        # 仅在用户点击候选时显示覆盖图；此处不自动显示
        if self.seed_list.count() == 0:
            self.canvas.clear_seed_image()

    def _on_seed_clicked(self, item: QtWidgets.QListWidgetItem):
        try:
            txt = item.text()
            num = ''
            for ch in txt.strip():
                if ch.isdigit():
                    num += ch
                else:
                    break
            sn = int(num) if num else int(txt)
            self._show_seed_image(sn)
        except Exception:
            pass

    def _show_seed_image(self, seed_number: int):
        seed_str = f"{seed_number:03d}"
        p = self.root / 'assets' / 'pattern-zh-CN' / f'{seed_str}.jpg'
        self.canvas.set_seed_image(p)
        # 记录当前展示的 mapID 用于复制
        self._current_display_seed = int(seed_number)

    # --- 后台识别结果回调与忙碌状态 ---
    def _set_busy(self, busy: bool):
        for w in (self.btn_toggle, self.btn_upload, self.btn_reset):
            w.setEnabled(not busy)
        if busy:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _on_recog_finished(self, res: Dict):
        # 更新 UI 状态
        amap = res.get('auto_map')
        anight = res.get('auto_nightlord')
        aseed = res.get('auto_seed')
        poi_preds = res.get('poi_preds') or {}
        final_map = res.get('final_map')
        ranked_top = res.get('ranked_top') or []
        ranked_scored = dict(res.get('ranked_scored') or [])

        if anight:
            self.chosen_nightlord = anight
            self._log(f"Auto-detected nightlord: {anight}")
        if final_map:
            self.chosen_map = final_map
            self.canvas.set_map(final_map)
            if amap:
                self._log(f"Auto-detected map: {amap}")
        if poi_preds:
            self.canvas.set_poi_states(poi_preds)
            self.poi_filter_enabled = True
            self.btn_toggle.setText('兴趣点筛选：开启')
        else:
            # 自动识图流程下，兴趣点预测缺失仅记录日志，不弹窗打断
            self._log('POI: 无自动预测，已跳过手动识别子流程（可查看日志或继续手动标注）。')
        # 若有排名结果：左侧列表仅显示 Top 候选；默认展示第一张覆盖图
        if ranked_top:
            self.seed_list.clear()
            for mid in ranked_top:
                sc = ranked_scored.get(int(mid))
                if sc is None:
                    self.seed_list.addItem(str(int(mid)))
                else:
                    self.seed_list.addItem(f"{int(mid)}  (score={int(sc)})")
            try:
                self._show_seed_image(int(ranked_top[0]))
            except Exception:
                pass
        else:
            self._refresh()

    # 复制当前显示的地图到底图（剪贴板）
    def _copy_current_display(self):
        seed = getattr(self, '_current_display_seed', None)
        if seed is None:
            # 若尚未点击，尝试取列表首项
            if self.seed_list.count() > 0:
                try:
                    txt = self.seed_list.item(0).text()
                    num = ''
                    for ch in txt.strip():
                        if ch.isdigit():
                            num += ch
                        else:
                            break
                    seed = int(num) if num else int(txt)
                except Exception:
                    seed = None
        if seed is None:
            QtWidgets.QMessageBox.information(self, '提示' if self._lang=='zh' else 'Info', '请先选择一张候选地图' if self._lang=='zh' else 'Please select a candidate first')
            return
        seed_str = f"{seed:03d}"
        p = self.root / 'assets' / 'pattern-zh-CN' / f'{seed_str}.jpg'
        pm = QtGui.QPixmap(str(p))
        if pm.isNull():
            QtWidgets.QMessageBox.information(self, '提示' if self._lang=='zh' else 'Info', '图片不存在' if self._lang=='zh' else 'Image not found')
            return
        QtWidgets.QApplication.clipboard().setPixmap(pm)
        self._log(('已复制到剪贴板：' if self._lang=='zh' else 'Copied to clipboard: ') + seed_str + '.jpg')


# === 后台工作对象 ===
class _RecognizeWorker(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(dict)

    def __init__(self,
                 root: Path,
                 recognizer: POIRecognizer,
                 dataset: Dataset,
                 chosen_map: str | None,
                 chosen_nightlord: str | None,
                 current_pois: list,
                 image_path: Path,
                 mem_params: Dict,
                 full_logs: bool):
        super().__init__()
        self.root = Path(root)
        self.recognizer = recognizer
        self.dataset = dataset
        self.chosen_map = chosen_map
        self.chosen_nightlord = chosen_nightlord
        self.current_pois = current_pois
        self.image_path = image_path
        self.mem_params = mem_params
        self.full_logs = bool(full_logs)

    @QtCore.pyqtSlot()
    def run(self):
        try:
            self.progress.emit("Worker started")
            poi_preds = {}

            # ======== 方框检测 ========
            try:
                self.progress.emit("========= 方框检测 =========")
                img0 = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
                if img0 is None:
                    self.progress.emit("[frame] load image failed")
                    frame_ok = False
                else:
                    _rect_abs, _rect_roi = detect_map_frame_cfg(self.root, img0, logger=self.progress.emit, save_debug_override=self.full_logs)
                    frame_ok = _rect_abs is not None
            except Exception as e:
                self.progress.emit(f"[frame] error: {e}")
                frame_ok = False

            # ======== 特殊地形识别 ========
            try:
                self.progress.emit("========= 特殊地形识别 =========")
                _sp = None
                if frame_ok:
                    if self.full_logs:
                        _sp = judge_special_map_from_image(self.root, self.image_path, logger=self.progress.emit)
                    else:
                        # 轻量路径：不保存 square 与可视化，仅做必要计算
                        # 复用 special_map 内部算法：先裁标准 square，再做直方图对比，但不落盘
                        try:
                            rect_abs, rect_roi = detect_map_frame_cfg(self.root, img0, logger=None, save_debug_override=False)
                            if rect_abs is not None:
                                x1, y1, x2, y2 = rect_abs
                                frame = img0[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                                square = _sp_standardize_608x632(frame)
                                regions = _sp_extract_regions(square)
                                cfg = AppConfig(self.root); cfg.load()
                                bins_h, bins_s = tuple(cfg.get('special_hist_bins', [50, 60]) or [50, 60])
                                margin = float(cfg.get('special_hist_margin', 0.02))
                                template_map = {
                                    'snow': ('cropped_1', 'base_cropped_1'),
                                    'volcano': ('cropped_2', 'base_cropped_2'),
                                    'rot': ('cropped_3', 'base_cropped_3'),
                                    'hidden': ('cropped_5', 'base_cropped_5'),
                                }
                                special_to_label = {
                                    'snow': 'Mountaintop',
                                    'volcano': 'Crater',
                                    'rot': 'Rotted Woods',
                                    'hidden': 'Noklateo',
                                }
                                scores = []
                                for region_name, patch in regions.items():
                                    sp_name, base_name = template_map[region_name]
                                    h_sp = _sp_load_tpl_hist(self.root, sp_name, bins_h, bins_s, Path(self.root) / 'data/maps/cache')
                                    h_base = _sp_load_tpl_hist(self.root, base_name, bins_h, bins_s, Path(self.root) / 'data/maps/cache')
                                    if h_sp is None or h_base is None:
                                        continue
                                    h_real = _sp_hsv_hist(patch, bins_h, bins_s)
                                    import numpy as _np
                                    # 复用 bhatta 距离：
                                    def _bhatta(h1, h2):
                                        h1 = _np.asarray(h1, _np.float32); h2 = _np.asarray(h2, _np.float32)
                                        h1 /= (float(_np.sum(h1)) + 1e-8); h2 /= (float(_np.sum(h2)) + 1e-8)
                                        coeff = float(_np.sum(_np.sqrt(h1 * h2)))
                                        return float(_np.sqrt(max(1e-8, 1.0 - coeff)))
                                    sc_sp = _bhatta(h_real, h_sp); sc_base = _bhatta(h_real, h_base)
                                    closer = 'base'
                                    if sc_sp + margin < sc_base:
                                        closer = f"special_{region_name}"
                                    elif sc_base + margin < sc_sp:
                                        closer = 'base'
                                    else:
                                        closer = 'uncertain'
                                    scores.append({'region': region_name, 'score_base': sc_base, 'score_special': sc_sp, 'closer': closer})
                                final = 'Default'
                                for s in scores:
                                    if str(s.get('closer', '')).startswith('special_'):
                                        key = s['region']
                                        final = special_to_label.get(key, 'Default')
                                        break
                                _sp = {'scores': scores, 'final': final}
                        except Exception:
                            _sp = None
                    if _sp and _sp.get('final'):
                        self.progress.emit(f"[special] summary: final={_sp.get('final')}")
                else:
                    self.progress.emit("[special] skipped due to frame failure")
            except Exception as e:
                self.progress.emit(f"[special] error: {e}")

            # ======== 夜王识别 ========
            try:
                self.progress.emit("========= 夜王识别 =========")
                if frame_ok:
                    # 直接复用已裁剪的 frame，避免重复方框检测与任何可能的落盘
                    if _rect_abs is not None:
                        x1, y1, x2, y2 = _rect_abs
                        pre_frame = img0[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    else:
                        pre_frame = None
                    _nk = recognize_nightking_from_image(self.root, self.image_path, logger=self.progress.emit, save_visuals=self.full_logs, pre_frame_bgr=pre_frame)
                else:
                    self.progress.emit("[nightking] skipped due to frame failure")
            except Exception as e:
                self.progress.emit(f"[nightking] error: {e}")

            # ======== 图标识别 ========
            try:
                self.progress.emit("========= 图标识别 =========")
                if not frame_ok:
                    self.progress.emit("[icons] skipped due to frame failure")
                    raise Exception("frame_failed_skip_icons")
                app_cfg = AppConfig(self.root); app_cfg.load()
                square = None
                if self.full_logs:
                    # 读取 square（由特殊地形阶段保存）
                    sq_dir = app_cfg.get('special_square_output_dir', 'outputs/crops_square') or 'outputs/crops_square'
                    sq_path = Path(self.root) / sq_dir / f"{self.image_path.stem}_sq.png"
                    self.progress.emit(f"[icons] square path: {sq_path.as_posix()}")
                    square = cv2.imread(str(sq_path), cv2.IMREAD_COLOR)
                    if square is None and frame_ok:
                        # 兜底：从内存 frame 生成 square（不落盘）
                        if _rect_abs is not None:
                            x1, y1, x2, y2 = _rect_abs
                            frame = img0[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                            square = _sp_standardize_608x632(frame)
                else:
                    # 轻量模式：直接基于内存 frame 生成 square（不触盘）
                    if frame_ok and _rect_abs is not None:
                        x1, y1, x2, y2 = _rect_abs
                        frame = img0[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                        square = _sp_standardize_608x632(frame)
                if square is not None:
                    map_label = (_sp or {}).get('final') or 'Default'
                    self.progress.emit(f"[icons] map_label: {map_label}")
                    clean_sq = prepare_clean_template_square(self.root, map_label, logger=self.progress.emit, target_size=(square.shape[1], square.shape[0]))
                    if clean_sq is None:
                        self.progress.emit(f"[icons] clean template not ready for {map_label}")
                    else:
                        thr_factor, expand_px = get_mask_params(self.root, map_label)
                        self.progress.emit(f"[icons] mask params: thr_factor={thr_factor}, expand_px={expand_px}")
                        mask, rois = build_diff_mask(square, clean_sq, thr_factor, expand_px)
                        self.progress.emit(f"[icons] rois: {len(rois)}")
                        dets = match_icons_full_then_filter(self.root, self.image_path.stem, square, mask, logger=self.progress.emit, make_visuals=self.full_logs)
                        # 归一化中心坐标输出（0..1）并构建打分输入
                        H, W = square.shape[0], square.shape[1]
                        detected_centers: Dict[str, List[Tuple[float, float]]] = {}
                        for name, rects in (dets or {}).items():
                            centers = []
                            for r in rects:
                                try:
                                    x, y, w, h = int(r[0]), int(r[1]), int(r[2]), int(r[3])
                                    cx = (x + w / 2.0) / float(max(1, W))
                                    cy = (y + h / 2.0) / float(max(1, H))
                                    centers.append((round(cx, 4), round(cy, 4)))
                                except Exception:
                                    continue
                            self.progress.emit(f"[icons] {name} centers_norm={centers}")
                            if centers:
                                detected_centers[name] = centers
                        # 导出全量日志与可视化
                        if self.full_logs:
                            try:
                                from core.template import export_full_image_logs
                                export_full_image_logs(self.root, self.image_path.stem, square, mask, logger=self.progress.emit)
                            except Exception as e:
                                self.progress.emit(f"[icons] export_full_image_logs error: {e}")
                            p_mask, p_icon = visualize_and_save(self.root, self.image_path.stem, square, mask, dets, logger=self.progress.emit)
                            self.progress.emit(f"[icons] outputs: mask={p_mask.as_posix()}, icons={p_icon.as_posix()}")

                        # ======== 候选缩小与打分 ========
                        self.progress.emit("========= 候选打分 =========")
                        # 夜王/地形收敛（识别结果优先，忽略 UI 手动选择）
                        nightlord_for_filter = None
                        if '_nk' in locals() and isinstance(_nk, dict):
                            nl = str(_nk.get('final') or '').strip()
                            if nl and nl != 'Unknown':
                                nightlord_for_filter = nl
                        special_for_filter = None
                        if _sp and _sp.get('final'):
                            special_for_filter = str(_sp.get('final'))
                        self.progress.emit(f"[rank] filter by detected: nightlord={nightlord_for_filter or 'ANY'}, special={special_for_filter or 'ANY'}")
                        cand_ids = narrow_candidates(nightlord_for_filter, special_for_filter)
                        self.progress.emit(f"[rank] narrowed candidates: count={len(cand_ids)}")
                        # 读取 CSV
                        csv_idx = load_constructs_csv(self.root)
                        if not csv_idx:
                            self.progress.emit("[rank] constructs_final.csv missing or empty -> skip ranking")
                        else:
                            # 读取配置容差
                            tol = float(app_cfg.get('rank_icon_coord_tolerance', 0.015))
                            self.progress.emit(f"[rank] coord tolerance={tol}")
                            scored = score_candidates(cand_ids, detected_centers, csv_idx, tol=tol)
                            # 保存 (mapID, score) 以便 UI 展示
                            setattr(self, '_ranked_scored', [(mid, sc) for (mid, sc, _md) in scored if sc > 0][:3])
                            # 过滤全 0 的情况
                            scored_nonzero = [(mid, sc, md) for (mid, sc, md) in scored if sc > 0]
                            # Top3
                            top = scored_nonzero[:3]
                            if top:
                                self.progress.emit("[rank] Top candidates (mapID, score):")
                                for (mid, sc, md) in top:
                                    self.progress.emit(f"[rank]  - map={mid}, score={sc}, matched={md}")
                            else:
                                self.progress.emit("[rank] all scores are 0 -> no ranking output")
                            # 写入 self._ranked_top 供 UI 使用
                            setattr(self, '_ranked_top', [mid for (mid, _sc, _md) in top])
            except Exception as e:
                self.progress.emit(f"[icons] error: {e}")

            # 汇总输出给 UI：返回 ranked_top，便于 UI 列表展示与默认覆盖显示
            ranked = getattr(self, '_ranked_top', None)
            ranked_scored = getattr(self, '_ranked_scored', None)
            self.finished.emit({
                'auto_map': None,
                'auto_nightlord': None,
                'auto_seed': None,
                'final_map': self.chosen_map,
                'poi_preds': poi_preds,
                'ranked_top': ranked or [],
                'ranked_scored': ranked_scored or []
            })
        except Exception as e:
            self.progress.emit(f"Worker error: {e}")
            self.finished.emit({'final_map': self.chosen_map, 'poi_preds': {}})


if __name__ == '__main__':
    # 允许直接运行本文件启动窗口（便于开发调试）
    app = QtWidgets.QApplication([])
    root = Path(__file__).resolve().parents[1]
    win = MainWindow(root)
    win.show()
    app.exec()
