# 服装造型分类与参考图智能配对引擎（ApparelMatcher）

> 纯本地、零显存、仅依赖 `Pillow` 与 `NumPy` 的服装造型六分类、参考图干净度评分与同造型智能配对工具。

[![CI](https://github.com/3090568928-hub/ApparelMatcher/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/ApparelMatcher/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-2563eb)](CHANGELOG.md)
[![Runtime](https://img.shields.io/badge/python-3.12%2B%20%7C%20Pillow%20%2B%20NumPy-0f766e)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

在服装商拍工作流中，面对成百上千张相机直出原片与历史成品图库时，人工逐张筛选同造型干净参考图既耗时又容易误选满屏促销文字的图片。ApparelMatcher 完全在本地 CPU 上运行，无需深度学习权重或 GPU，通过 D65 CIE `L*a*b*` 前景分割、简化 HOG 几何特征、边缘杂物干净度评分与增量 SQLite WAL 索引，快速完成参考库建库、原片造型归类、`.cr2` 同名关联及 Top-K 同造型参考图配对。

## 目录导航

- [处理流水线](#处理流水线)
- [核心功能与算法详解](#核心功能与算法详解)
- [安装与完整 CLI 速查](#安装与完整-cli-速查)
- [设计原则与安全边界](#设计原则与安全边界)
- [项目目录结构](#项目目录结构)
- [离线测试与验证](#离线测试与验证)
- [常见问题与排障](#常见问题与排障)
- [开源协议与英文摘要](#开源协议与英文摘要)

---

## 处理流水线

```mermaid
flowchart LR
    A["参考图库 (只读)"] --> B["安全枚举 (lstat / 跳过云占位符与重解析点)"]
    B --> C["特征提取 (D65 Lab 四角背景分割 + 干净度评分)"]
    C --> D["SQLite WAL 增量特征库 (48维结构 / 12维主色)"]
    E["相机直出原片 (只读)"] --> F["造型六分类与 .cr2 同名关联"]
    F --> G["同造型优先与干净度加权 Top-K 检索"]
    D --> G
    G --> H["match_plan.json + 深蓝灰离线交互 HTML 画册"]
```

---

## 核心功能与算法详解

### 1. 六类服装造型自动分类（`classify_pose`）

将图像等比缩放（默认 `max_side = 256`）并转换至 D65 CIE `L*a*b*` 空间，基于四角背景共识距离执行粗分割与形态学清理，兼容白色、浅灰及深色影棚板；结合前景纵横比、占空比、对称度、上下宽度比与简化 HOG 方向直方图输出六类造型标签及对应精修预设建议（`POSE_PRESET_MAP`）：

| 造型标签 | 中文说明 | 典型形态特征 | 推荐精修预设 |
| :--- | :--- | :--- | :--- |
| `hanging_top` | 挂拍上衣 | 上宽下敛、垂直悬垂轮廓 | `studio_shadow` |
| `hanging_shorts` | 挂拍短裤 | 下半部对称分叉、紧凑竖幅 | `studio_shadow` |
| `folded_square` | 方折平铺 | 接近矩形高占空比、边缘平直 | `ecommerce_white` |
| `folded_pants` | 折腿长裤 | 修长折迭轮廓与纵轴对齐 | `studio_shadow` |
| `stacked_multi` | 多色叠衣 | 多色层叠块面与水平分层纹理 | `ecommerce_white` |
| `closeup_detail` | 局部细节特写 | 高占空比、无明显完整外轮廓 | `warm_home_3d` |

### 2. 参考图干净度评分（`clean_score`）

成品图库常混入带有促销角标、价格横幅或大字文案的封面图。引擎通过检测边缘与四角区域的高对比笔画密度、高饱和贴片占比及条带特征，计算 `clean_score`（范围 `0.0–1.0`），配合 `--min-clean-score`（默认 `0.5`）过滤杂乱图，优先推荐干净的高质量棚拍参考图。

### 3. 增量 SQLite WAL 索引（`index-refs`）

- 按一级目录执行确定性分层抽样（默认上限 `--max-files 3000`，传 `0` 表示不限数量），保证多品类参考图均匀入库。
- 基于 `(mtime_ns, file_size)` 跳过未变动记录，避免二次全量解码。
- 默认跳过内部备份与审核子目录（如 `_备份`、`_审核图`），确需扫描可显式传入 `--include-internal-dirs`。

### 4. 同造型优先检索与预处理建议（`match` / `report`）

- 结合 **48 维**轮廓径向分布/占空比/HOG 结构向量、**`clean_score`** 与 **12 维**主色向量执行加权匹配，输出 Top-K 同造型参考图。
- 自动在同目录内大小写不敏感查找同名 `.cr2` 原始文件（`find_companion_cr2`）。
- 同步计算主体倾斜角校正建议、外框杂物安全预裁比例与推荐预设，写入 `match_plan.json`。
- 调用 `render_match_gallery_html` 生成离线深蓝灰交互画册 `match_gallery.html`（内置 Base64 缩略图与按造型筛选栏，也可通过 `report` 子命令从已有 `match_plan.json` 独立重绘）。

---

## 安装与完整 CLI 速查

### 安装运行时依赖

需要 Python `3.12+`，仅依赖 `Pillow>=10.0` 与 `numpy>=1.24`：

```bash
git clone https://github.com/3090568928-hub/ApparelMatcher.git
cd ApparelMatcher
python -m pip install -r requirements.txt
python -B apparel_matcher.py --version
```

可选注册命令别名 `apparel-matcher`：

```bash
python -m pip install --no-build-isolation --no-deps -e .
apparel-matcher --help
```

### 全局选项与子命令参数表

| 子命令 | 参数 | 默认值 / 约束 | 说明 |
| :--- | :--- | :--- | :--- |
| 全局 | `--version` / `--help` | — | 查看版本号（`1.0.0`）或帮助信息 |
| `index-refs` | `<ref_dir>` | 必填位置参数 | 参考图库根目录（严格只读） |
| `index-refs` | `--db <path>` | 必填 | 输出 SQLite WAL 特征数据库路径 |
| `index-refs` | `--max-files <int>` | `3000` | 最大索引文件数，`0` 表示不限制 |
| `index-refs` | `--include-internal-dirs` | 关闭 | 允许扫描内部备份/审核子目录 |
| `index-refs` | `--hydrated-only` | 默认开启 | 跳过未水合云盘占位符文件 |
| `index-refs` | `--include-offline` | 关闭 | 显式允许扫描云端脱机占位符 |
| `index-refs` | `--json` | 关闭 | 输出 JSON 汇总至 stdout |
| `match` | `<raw_inputs...>` | 必填位置参数 | 待匹配原片文件或目录（只读，支持多个） |
| `match` | `--db <path>` | 必填 | 已构建的参考库 SQLite 路径 |
| `match` | `--out-dir <dir>` | 必填 | `match_plan.json` 与 `match_gallery.html` 输出目录 |
| `match` | `--limit <int>` | `20` | 单次最大匹配原片数量 |
| `match` | `--top-k <int>` | `3` | 每张原片返回的同造型参考图数量 |
| `match` | `--min-clean-score <float>` | `0.5` | 参考图最低干净度门槛 |
| `match` | `--hydrated-only` | 默认开启 | 跳过云端未水合占位符 |
| `match` | `--include-offline` | 关闭 | 显式允许扫描云端脱机占位符 |
| `match` | `--json` | 关闭 | 输出 JSON 汇总至 stdout |
| `report` | `<plan_json>` | 必填位置参数 | 已有 `match_plan.json` 路径 |
| `report` | `--out <html_path>` | 必填 | 输出 HTML 画册路径 |
| `report` | `--json` | 关闭 | 输出 JSON 汇总至 stdout |

### 典型实战命令

```bash
# 1. 对参考图库增量建库（SQLite WAL，默认跳过云端未水合占位符）
python -B apparel_matcher.py index-refs ./refs --db ./state/refs.db \
  --max-files 3000 --hydrated-only --json

# 2. 对相机直出原片归类并配对 Top-3 同造型干净参考图
python -B apparel_matcher.py match ./raw_photos --db ./state/refs.db \
  --out-dir ./state/out --limit 20 --top-k 3 --min-clean-score 0.5 --json

# 3. 基于现有 match_plan.json 独立重新渲染交互 HTML 画册
python -B apparel_matcher.py report ./state/out/match_plan.json \
  --out ./state/out/match_gallery.html --json
```

---

## 设计原则与安全边界

- **源目录严格只读**：全流程仅读取输入图像与目录元数据，拒绝将 `--out-dir` 指向输入原片目录。
- **资源与大图上限**：强制约束单文件 `80 MiB`（`MAX_FILE_BYTES`）与单图 `48 MP`（`MAX_IMAGE_PIXELS`），防止超大异常图片耗尽内存。
- **云盘占位符零误拉取**：默认启用 `--hydrated-only`，在打开文件之前通过 `os.lstat()` 检查 Windows `FILE_ATTRIBUTE_OFFLINE (0x1000)`、`FILE_ATTRIBUTE_RECALL_ON_OPEN (0x40000)`、`FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS (0x400000)` 及 CFAPI 标签，避免批量扫描时意外触发云盘全量下载。
- **重解析点与附属文件防护**：默认跳过 macOS `._*` 附属文件、符号链接及非 CFAPI 的 Windows NTFS Junction/挂载点（`0xA0000003` / `0xA000000C`），并禁止通过链接目录写入数据库或 HTML 报告。
- **离线报告卫生与脱敏**：HTML 画册采用深蓝灰主题（`#0f172a` / `#162033`），零 `#000000` 纯黑背景、零外部 CDN、零 `setInterval`、零 `innerHTML` 动态拼接，所有动态文本经 `html.escape` 转义，路径与错误信息经 `redact_text` / `redact_label` 脱敏。

---

## 项目目录结构

```text
ApparelMatcher/
├── .github/workflows/ci.yml      # ubuntu-latest + windows-latest Python 3.12 CI
├── .gitignore
├── CHANGELOG.md                  # v1.0.0 变更记录
├── LICENSE                       # MIT 许可证
├── README.md                     # 项目首页文档
├── apparel_matcher.py            # 分割特征、干净度评分、SQLite 索引、配对与画册 CLI
├── pyproject.toml                # 包元数据与 apparel-matcher 入口
├── requirements.txt              # 运行时依赖（Pillow>=10.0, numpy>=1.24）
└── tests/
    ├── __init__.py
    ├── test_apparel_matcher.py   # 22 项分类、建库、配对、占位符安全离线单测
    └── test_privacy.py           # 4 项结构化隐私与二进制卫生门禁
```

---

## 离线测试与验证

CI 在 `ubuntu-latest` 与 `windows-latest`（Python `3.12`）运行字节编译、全部 **26** 项离线单测与 CLI 冒烟：

```bash
python -B -m compileall -q apparel_matcher.py tests
python -B -m unittest discover -s tests -v
python -B apparel_matcher.py --version
python -B apparel_matcher.py --help
```

`tests/test_privacy.py` 使用通用结构化模式检查隐私卫生，并支持通过 `APPARELMATCHER_PRIVACY_DENYLIST` 环境变量或本地忽略的 `.privacy-denylist` 扩展字面量检查。

---

## 常见问题与排障

| 现象 | 排查与解决方法 |
| :--- | :--- |
| 扫描网盘同步目录时跳过大量文件 | 默认 `--hydrated-only` 会跳过仅在云端的占位符；先将需要扫描的目录设为本地保留，或确需触发下载时显式加 `--include-offline`。 |
| 某造型找不到足够参考图 | 适当降低 `--min-clean-score`（如 `0.35`）或提高 `index-refs --max-files` 索引上限。 |
| 为什么 `.cr2` 没出现在索引里 | 配对引擎对常见光栅图执行分割匹配，并在 `match` 阶段通过 `find_companion_cr2` 自动关联同目录同名 `.cr2` 源文件。 |
| HTML 画册体积较大 | 默认内嵌 Base64 缩略图实现单文件离线浏览；可通过 `--limit` 控制单批次生成条数。 |

---

## 开源协议与英文摘要

本项目采用 [MIT License](LICENSE) 开源发布。

<details>
<summary>English Documentation</summary>

# ApparelMatcher v1.0.0

Pure-local, zero-VRAM **apparel pose classifier and reference image matcher** built solely on `Pillow>=10.0`, `numpy>=1.24`, and the Python `3.12+` standard library.

Repository: [https://github.com/3090568928-hub/ApparelMatcher](https://github.com/3090568928-hub/ApparelMatcher)

## Capabilities

- **6-Class Pose Classification**: D65 CIE `L*a*b*` corner-consensus foreground segmentation with morphological cleanup (`hanging_top`, `hanging_shorts`, `folded_square`, `folded_pants`, `stacked_multi`, `closeup_detail`) mapped to suggested retouch presets.
- **Cleanliness Scoring**: Estimates perimeter promotional text strokes, saturated badges, and banners (`clean_score` in `[0.0, 1.0]`).
- **Incremental SQLite WAL Index (`index-refs`)**: Deterministic stratified sampling across top-level folders, caching `(mtime_ns, file_size)` and skipping internal backup dirs by default.
- **Same-Pose Retrieval (`match` / `report`)**: 48-dim contour/occupancy/HOG shape embedding + cleanliness score + 12-dim color vector, companion `.cr2` pairing, tilt/crop advice, and offline `#0f172a` HTML gallery with embedded Base64 thumbnails.

## CLI & Safety

```bash
pip install -r requirements.txt
python -B apparel_matcher.py index-refs ./refs --db ./state/refs.db --max-files 3000 --hydrated-only --json
python -B apparel_matcher.py match ./raw_photos --db ./state/refs.db --out-dir ./state/out --limit 20 --top-k 3 --min-clean-score 0.5 --json
python -B apparel_matcher.py report ./state/out/match_plan.json --out ./state/out/match_gallery.html --json
python -B -m unittest discover -s tests -v
```

Enforces read-only inputs, `48 MP` / `80 MiB` ceilings, `--hydrated-only` cloud placeholder skipping via `os.lstat()`, symlink/NTFS junction protection, and strict XSS-free offline HTML hygiene. Licensed under [MIT](LICENSE).

</details>
