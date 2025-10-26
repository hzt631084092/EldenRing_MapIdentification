### Nightreign 地图筛选（NEWVERISION）技术说明（统一版）

## 项目总览
- 本地离线应用，用于基于“夜王/特殊地形/POI”筛选地图种子，并支持从截图自动识别关键信息提高筛选效率。
- 两大功能面向：
  - 手动筛选：在 UI 勾选夜王/地形、点击 POI 标注，实时过滤候选种子；可覆盖显示种子大图确认。
  - 截图识别：上传游戏截图，在后台线程完成 frame 定位 → 方形标准化裁剪 → 特殊地形判别（plan2）→ 图标匹配可视化 → 夜王识别（日志）。
- 设计原则：性能优先、稳定可回退、模块解耦、配置驱动，所有资源位于 `NEWVERISION` 内独立运行。

## 运行与依赖
- 启动：`scripts/start.ps1` 或 `python main.py`（建议使用 PowerShell）。
- 依赖：见 `requirements.txt`（PyQt6、opencv-python、numpy、PyYAML、psutil）。
- 输出：`outputs/`（裁剪、可视化、调试）、`logs/`（启动与运行日志）。

## 数据与资源
- 必需：
  - `dataset/dataset.json`（种子库）
  - `assets/pattern-zh-CN/{000..}.jpg`（各种子底图，768×768 基准）
  - `assets/images/*-POI.png` 与 `assets/images/{church,mage-tower,village}.png`（UI 底图与图标）
- 计划内素材：
  - `data/maps/{0,1,2,3,5}_fixed.png`（纯净地形模板，供 plan2 对比）
  - `data/icons/construct/{30,32,34,38,40,41}.png`（构造体图标模板）

## 目录与模块职责
- `main.py`：应用入口，加载 `AppConfig`，创建并展示 `ui/window.MainWindow`。
- `ui/window.py`：
  - `MapCanvas`：右侧画布。根据 `MAP_IMAGES` 绘制底图，绘制/命中 POI，支持覆盖显示选中的种子大图。
  - `MainWindow`：左侧交互（夜王/地形按钮、POI 开关、上传/重置）、候选列表、日志页；管理状态与刷新；内存自适应策略。
  - `_RecognizeWorker`（Qt 线程对象）：执行识别流水线，逐步向日志页输出进度，结束后回填 UI 状态。
- `core/data.py`：常量（`CANVAS_SIZE/COORD_BASE_SIZE/MAPS/NIGHTLORDS/...`）；`Dataset` 提供种子加载与查询、`poi_type_at` 用于 POI 一致性核验。
- `core/filter.py`：`filter_seeds(...)` 将夜王/地形/POI 三者组合过滤候选，POI 采用坐标容差比对真实标签。
- `core/cv.py`：截图识别基类 `POIRecognizer`（旧圆形链路保留参考，当前统一返回 `unknown`）。包含：
  - `_detect_frame_then_circle`（基于方框推导圆参数）、`_crop_to_768`（圆形遮罩 + 归一化保存）。
  - `auto_detect_map_and_nightlord`（旧行打分逻辑）保留参考；新 UI 流程不调用。
- `core/special_map.py`：plan2 特殊地形判别主入口 `judge_special_map_from_image(...)`。流程：
  - 借助 `core/example.detect_map_frame_cfg` 在右半屏定位地图 frame；
  - 将 frame 标准化到 744×748 → 按差值分摊裁到 608×632 → 四周再裁 10% 生成 square（可保存至 `outputs/crops_square/`）；
  - 切出四个 25% 区域，计算 HSV(H,S) 直方图，与 `data/maps/{cropped_X,base_cropped_X}.png` 对比（Bhattacharyya 距离，越小越相似）；
  - 若存在任一分区更接近特殊模板（含安全边界 `special_hist_margin`），直接判定为对应地形，否则为 `Default`；日志输出明细分值与结论。
- `core/template/*`：plan2 图标识别与可视化：
  - `prepare.py/prepare_clean_template_square`：按截图尺寸生成“纯净模板的 10%裁剪图”，并缓存到 `data/maps/cache`。
  - `mask.py/build_diff_mask`：与纯净模板做差，计算自适应阈值 + 形态学膨闭得到掩膜与 ROI；参数来自 `config.plan2.yaml.mask`。
  - `matcher.py/match_icons_full_then_filter`：在全图执行 Basic/Edge-NCC（按图标通道/子模板/多尺度），通道内 NMS 后做同域/交叉融合，再按掩膜重叠率过滤；支持 `flask` 的 Chroma 先验与 RGB 二验。
  - `visualize.py/visualize_and_save`：输出 `_mask.png` 与 `_icons.png`；`logs.py/export_full_image_logs` 导出全量匹配日志（便于排查）。
- `core/nightking.py`：夜王识别（SIFT/ORB + Ratio + 可选 Mutual + RANSAC），在 frame 的可配置 ROI 执行，输出日志与可视化（`outputs/nightking_vis/`）。
- `core/example.py`：方框检测实现（关键，勿删）；`detect_map_frame_cfg` 被特殊地形/夜王/旧链路调用。
- `core/patterns_loader.py` + `core/patterns.py`：旧版“行打分”能力与工具函数，作为备选/研究用途保留。
- `scripts/start.ps1`：运行器（可选创建 venv、安装依赖、捕获 stdout/stderr 至 `logs/`）。

## 交互与端到端流程
- 手动筛选：
  1) 选择夜王（可再次点击取消）。
  2) 选择特殊地形（再次点击取消，并清空右侧底图/标注状态）。
  3) 开启“兴趣点筛选”，点击 POI 选择类型（教堂/法师塔/村落/其他/未知/清除），候选列表实时刷新；点击候选显示种子大图覆盖画布。
- 上传截图识别：
  1) 选择图片后启动后台线程；输出内存保护参数与关键阶段日志。
  2) 特殊地形（plan2）：保存 square（可选），输出每区分值与最终地形、掩膜与图标匹配图至 `outputs/plan2_vis/`。
  3) 夜王识别：在 ROI 执行特征匹配，输出 Top 排序与最终结论；保存可视化。
  4) UI 回填：若识别出 `final_map`/POI 预测则写回；默认不自动勾选夜王/地图（避免误导），仍可人工继续筛选。

## 配置（关键项）
- `config.yaml`：
  - 圆/面板几何：`full_map_hough_circle_thres`、`full_map_error_threshold`、`earth_shifting_error_threshold`、`map_panel_roi`、`center_rel_tolerance_ratio`、`radius_rel_tolerance_ratio`、`hough_radius_search_ratio`。
  - I/O：`save_cropped_map`、`cropped_map_dir`、`save_frame_bbox`、`frame_bbox_dir`、`plan2_vis_dir`、`special_square_output_dir`、`special_save_square_crop`、`special_template_cache_dir`。
  - plan2 判别：`special_hist_bins [H,S]`、`special_hist_margin`。
  - 夜王识别：`nightking_*` 参数组（ROI、SIFT、匹配、阈值、打分、可视化目录）。
  - 内存保护：`max_memory_mb`（UI 将自适应 ROI 尺寸、尺度列表与阈值）。
- `config.plan2.yaml`：
  - `icons.{fortress,ruin,camp,cathedral,mage_tower,flask}`：通道/多尺度/阈值/子模板/融合/NMS/色度先验参数。
  - `colors`：各图标在 `_icons.png` 的绘制颜色（BGR）。
  - `mask`：按地形的差异掩膜参数（`thr_factor/expand_px`）。
  - `post_filter.overlap_min_by_mask`：掩膜重叠率阈值。

## 输出约定
- `outputs/crops/`：圆形遮罩归一化（768×768）。
- `outputs/crops_square/`：方形标准化后四周裁 10% 的 square（487×505，源于 608×632）。
- `outputs/plan2_vis/`：`*_mask.png` 与 `*_icons.png`，以及每图标的分层可视化。
- `outputs/nightking_vis/`：夜王识别的 ROI 关键点图等。
- `outputs/frame_debug/`：方框检测的调试图。

## 性能与稳定性
- 触发式执行，无后台空跑；框定位 → 方形标准化 → ROI 内/掩膜内匹配，避免全图密集搜索。
- 模板/直方图缓存（`data/maps/cache`），复用清洁模板与 hist；方框调试可按需关闭。
- 插值规则：缩小一律 `INTER_AREA`；放大一律 `INTER_CUBIC`（默认 `INTER_LINEAR` 禁用）。
- 内存保护：超过阈值按档降级 ROI/尺度/阈值，避免 UI 卡顿。

## 注意事项
- `core/example.py` 为关键依赖（方框检测）；`cv.py/special_map.py/nightking.py` 都会尝试导入其 `detect_map_frame_cfg`，请勿删除。
- `core/cv.py.infer_poi_types(...)` 当前返回全 `unknown`，仅保留圆形链路作为参考；POI 自动识别将基于 plan2 的 frame/square 体系另行实现。
- `core/patterns.py` 系列作为旧行打分能力保留，默认 UI 不调用；如需使用需保证 `data/csv/*.csv` 齐全。

## 扩展点（建议）
- plan2 图标识别结果回填 POI 标注策略（如以候选置信度自动填充“教堂/法师塔/村落”）。
- plan2 分数在 UI 展示与快速调参（从 `config.plan2.yaml` 热加载）。
- 第二判据（SSIM/颜色矩）在“uncertain”时触发；多模融合提高鲁棒性。

## 验收要点
- 上传截图后：
  - `outputs/crops_square/` 生成 `{stem}_sq.png`；
  - `outputs/plan2_vis/` 出现 `{stem}_mask.png` 与 `{stem}_icons.png`；
  - 日志页打印 plan2 分区对比分值与最终地形结论；
  - 夜王识别在日志页输出 Top 列表与最终结论（可视化文件可选）。

## 快速排查清单
- 看不到框/裁剪图：检查 `config.yaml.map_frame_detect` 与 `outputs/frame_debug/` 是否生成调试图。
- 没有 square：检查 `special_save_square_crop` 与输出目录是否存在写权限。
- 掩膜为全黑/全白：调低/调高 `config.plan2.yaml.mask.*.thr_factor`，或校正 `expand_px`。
- 图标框过多/过少：调整 `icons.*.basic/edge.thr`、`per_scale_topk`、`single_channel_topk` 与 `post_filter.overlap_min_by_mask`。

## 资源与检查
- 运行前确认：`config.yaml` 存在；如启用旧行打分，确保 `data/csv/*.csv` 就位。
- 必要素材与缓存目录存在（`assets/pattern-zh-CN/`、`data/maps/`、`data/icons/`、`data/maps/cache/`）。

## 附：命名映射
- 地形标签与模板：`Default→0_fixed.png`，`Mountaintop→1_fixed.png`，`Crater→2_fixed.png`，`Rotted Woods→3_fixed.png`，`Noklateo→5_fixed.png`。

