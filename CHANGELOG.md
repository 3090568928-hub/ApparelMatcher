# Changelog

## [1.0.0] - 2026-12-29

### Added
- **6-Class Apparel Pose Classifier**: Pure NumPy + Pillow D65 CIE `L*a*b*` corner-consensus foreground segmentation with morphological cleanup, classifying images into `hanging_top`, `hanging_shorts`, `folded_square`, `folded_pants`, `stacked_multi`, and `closeup_detail`.
- **Cleanliness & Preprocessing Advisor**: Scores perimeter promotional text/badge clutter (`clean_score`) to rank uncluttered studio references ahead of overlay-heavy images, and estimates principal-axis tilt rotation, outer clutter crop margin, and preset recommendations.
- **SQLite WAL Incremental Indexer (`index-refs`)**: Stratifies sampling deterministically across category folders, caches `(mtime_ns, file_size)` to skip unchanged entries, and ignores internal backup directories and macOS `._*` sidecars.
- **Same-Pose Reference Matching (`match`) & Standalone Renderer (`report`)**: Combines 48-dim contour radial/occupancy/HOG shape vectors, cleanliness score, and 12-dim color vectors with companion `.cr2` detection, exporting `match_plan.json` and a self-contained dark slate-blue HTML gallery (`#0f172a`, zero external CDNs, zero `innerHTML`, zero `setInterval`).
- **Cloud-Placeholder & Reparse-Point Protection**: Defaults to `--hydrated-only`, inspecting `os.lstat()` before file open to skip `FILE_ATTRIBUTE_OFFLINE`, `FILE_ATTRIBUTE_RECALL_ON_OPEN`, `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS`, symlinks, and NTFS junctions.
- **Cross-Platform Tests & CI**: 22 offline unit tests + 4 generic structural privacy tests on `ubuntu-latest` and `windows-latest` (Python 3.12) with isolated `PYTHONPYCACHEPREFIX`.
