# 服装造型分类与参考图智能配对引擎（ApparelMatcher）

> 基于纯本地 Pillow 与 NumPy 的零显存服装造型识别、参考图干净度评分及同造型配对工具。

[![CI](https://github.com/3090568928-hub/ApparelMatcher/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/ApparelMatcher/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)

仓库地址：[https://github.com/3090568928-hub/ApparelMatcher](https://github.com/3090568928-hub/ApparelMatcher)

## 核心能力

- **六类服装造型识别**：在 D65 CIE `L*a*b*` 空间执行四角自适应背景分割与形态学清理（兼容白色、浅灰及深色影棚板），基于几何轮廓特征与简化 HOG 将服装划分为六类拍摄造型。
- **参考图干净度加权**：检测边缘及四角区域的高对比文字笔画、高饱和促销贴片与横幅条带，输出 `clean_score`（`0.0`–`1.0`），在配对时优先推荐无叠加文字干扰的纯净成品图。
- **增量 SQLite WAL 参考库**：`index-refs` 支持按一级目录分层确定性抽样，依据 `(mtime_ns, file_size)` 跳过未变更文件，避免重复解码。
- **同造型优先检索与预处理建议**：`match` 结合 48 维结构向量、干净度分与 12 维主色向量输出 Top-K 同造型参考图，自动关联同目录同名 `.cr2` 文件，并给出倾斜校正角度、外框预裁比例与精修预设建议。
- **离线深蓝灰配对画册**：同步生成 `match_plan.json` 与自包含交互画册 `match_gallery.html`（内置 Base64 缩略图与按造型筛选栏，零外部依赖）。

| 造型标签 | 中文说明 | 推荐预设 |
| :--- | :--- | :--- |
| `hanging_top` | 挂拍上衣 | `studio_shadow` |
| `hanging_shorts` | 挂拍短裤 | `studio_shadow` |
| `folded_square` | 方折平铺 | `ecommerce_white` |
| `folded_pants` | 折腿长裤 | `studio_shadow` |
| `stacked_multi` | 多色叠衣 | `ecommerce_white` |
| `closeup_detail` | 局部细节特写 | `warm_home_3d` |

## 快速开始

```bash
# 安装轻量依赖（仅 Pillow 与 NumPy，零深度学习权重）
pip install -r requirements.txt

# 查看版本与帮助
python -B apparel_matcher.py --version
python -B apparel_matcher.py --help

# 1. 增量索引参考图库（SQLite WAL 模式，默认跳过云端未水合占位符）
python -B apparel_matcher.py index-refs ./refs --db ./state/refs.db --max-files 3000 --hydrated-only --json

# 2. 对相机直出原片分类并匹配 Top-3 同造型干净参考图
python -B apparel_matcher.py match ./raw_photos --db ./state/refs.db --out-dir ./state/out --limit 20 --top-k 3 --min-clean-score 0.5 --hydrated-only --json

# 3. 基于已有 match_plan.json 独立重新渲染 HTML 画册
python -B apparel_matcher.py report ./state/out/match_plan.json --out ./state/out/match_gallery.html --json

# 运行离线单元测试与隐私卫生门禁
python -B -m unittest discover -s tests -v
```

## 设计原则与安全边界

```mermaid
flowchart LR
    A["参考图库 (只读)"] --> B["安全枚举 (lstat / 跳过云占位符与重解析点)"]
    B --> C["Lab 背景分割与干净度评分"]
    C --> D["SQLite WAL 增量特征库"]
    E["相机直出原片 (只读)"] --> F["造型识别与 .cr2 同名关联"]
    F --> G["同造型优先与结构加权检索"]
    D --> G
    G --> H["match_plan.json 与离线深蓝灰 HTML 画册"]
```

- **源目录严格只读**：全流程仅读取输入图像与目录元数据，拒绝将 `--out-dir` 指向输入原片目录。
- **云占位符零误拉取**：默认开启 `--hydrated-only`，在读取文件前通过 `os.lstat()` 跳过带有 `FILE_ATTRIBUTE_OFFLINE (0x1000)`、`FILE_ATTRIBUTE_RECALL_ON_OPEN (0x40000)` 或 `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS (0x400000)` 标记的未水合占位符（如需强制扫描可显式传入 `--include-offline`）。
- **路径与链接防护**：默认跳过 `._*` 附属文件、符号链接及非 CFAPI 的 Windows NTFS Junction/重解析点，并禁止通过链接目录写入数据库或报告。
- **离线报告卫生**：HTML 画册采用深蓝灰主题（`#0f172a` / `#162033`），不含 `#000000` 纯黑背景、无外部 CDN、无 `setInterval`、无 `innerHTML` 动态拼接，所有动态文本均经过 `html.escape` 转义与路径脱敏。
- **开源协议**：[MIT License](LICENSE)。

---

<details>
<summary>English Documentation</summary>

# ApparelMatcher

> Pure-local, zero-VRAM apparel pose classifier and reference image matcher built on Pillow and NumPy.

Repository: [https://github.com/3090568928-hub/ApparelMatcher](https://github.com/3090568928-hub/ApparelMatcher)

## Capabilities

- **6-Class Pose Classification**: D65 CIE `L*a*b*` corner-consensus foreground segmentation with morphological cleanup (robust across white, gray, and dark studio backdrops), classifying garments into `hanging_top`, `hanging_shorts`, `folded_square`, `folded_pants`, `stacked_multi`, and `closeup_detail`.
- **Cleanliness Scoring**: Estimates promotional text strokes, saturated sticker badges, and banner ribbons in perimeter bands (`clean_score` in `[0.0, 1.0]`) to prioritize uncluttered reference images.
- **Incremental SQLite WAL Indexing (`index-refs`)**: Deterministic stratified sampling across top-level folders, caching `(mtime_ns, file_size)` to skip unchanged entries and skipping backup/internal directories and macOS `._*` files.
- **Same-Pose Retrieval & Advice (`match` / `report`)**: Combines 48-dim contour radial/occupancy/HOG shape embeddings, cleanliness score, and 12-dim color vectors, pairs companion `.cr2` files case-insensitively, and recommends tilt rotation, outer crop margins, and retouch presets.
- **Self-Contained Gallery**: Emits `match_plan.json` and an offline dark slate-blue interactive HTML gallery (`#0f172a`, embedded Base64 thumbnails, zero external CDNs, zero `setInterval`, zero `innerHTML`).

## Quick Start

```bash
pip install -r requirements.txt

python -B apparel_matcher.py --version
python -B apparel_matcher.py --help
python -B apparel_matcher.py index-refs ./refs --db ./state/refs.db --max-files 3000 --hydrated-only --json
python -B apparel_matcher.py match ./raw_photos --db ./state/refs.db --out-dir ./state/out --limit 20 --top-k 3 --min-clean-score 0.5 --hydrated-only --json
python -B apparel_matcher.py report ./state/out/match_plan.json --out ./state/out/match_gallery.html --json
python -B -m unittest discover -s tests -v
```

## Design Principles & Safety

- **Read-Only Inputs**: Never modifies source directories and refuses writing outputs into input directories.
- **Cloud Placeholder Safety**: Defaults to `--hydrated-only`, inspecting `os.lstat()` attributes before opening files to avoid recalling `OFFLINE` / `RECALL_ON_OPEN` / `RECALL_ON_DATA_ACCESS` cloud placeholders.
- **Link & Reparse Protection**: Skips `._*` sidecars, symlinks, and non-CFAPI Windows NTFS junctions on both input discovery and output writes.
- **Cross-Platform Privacy Hygiene**: Includes structural privacy tests with optional `APPARELMATCHER_PRIVACY_DENYLIST` / `.privacy-denylist` extensions.

## License

[MIT](LICENSE)

</details>
