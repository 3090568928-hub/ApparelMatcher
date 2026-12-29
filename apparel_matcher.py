#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apparel_matcher.py — Pure-local apparel pose classifier & reference image matcher.

Zero deep-learning weights, zero VRAM usage, zero network access.
Uses only Python 3.12 stdlib + Pillow + NumPy.
Strictly read-only on all input image directories; skips macOS AppleDouble (._*),
dangerous symlinks/NTFS junctions, and Windows cloud-only placeholders by default.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import base64
import datetime as dt
import hashlib
import html
import io
import json
import math
import os
import re
import sqlite3
import stat
import time
import urllib.parse
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

VERSION = "1.0.0"
__version__ = VERSION

SUPPORTED_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SKIP_INTERNAL_DIRS: frozenset[str] = frozenset(
    {"_备份", "_审核图", "__pycache__", ".git", ".venv", "venv", "node_modules"}
)

MAX_IMAGE_PIXELS = 48_000_000
MAX_FILE_BYTES = 80 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Windows file attribute & reparse-tag constants
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x00040000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000
OFFLINE_ATTR_MASK = (
    FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)
IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
IO_REPARSE_TAG_SYMLINK = 0xA000000C
CFAPI_REPARSE_TAG_BASE = 0x9000001A
CFAPI_REPARSE_TAG_MASK = ~0x0000F000

POSE_LABELS: dict[str, str] = {
    "hanging_top": "挂拍上衣",
    "hanging_shorts": "挂拍短裤",
    "folded_square": "方折平铺",
    "folded_pants": "折腿长裤",
    "stacked_multi": "多色叠衣",
    "closeup_detail": "局部细节特写",
}

POSE_PRESET_MAP: dict[str, str] = {
    "hanging_top": "studio_shadow",
    "hanging_shorts": "studio_shadow",
    "folded_pants": "studio_shadow",
    "folded_square": "ecommerce_white",
    "stacked_multi": "ecommerce_white",
    "closeup_detail": "warm_home_3d",
}

POSE_COMPAT: dict[str, tuple[str, ...]] = {
    "hanging_top": ("hanging_top", "folded_square", "hanging_shorts"),
    "hanging_shorts": ("hanging_shorts", "folded_pants", "hanging_top"),
    "folded_square": ("folded_square", "stacked_multi", "hanging_top"),
    "folded_pants": ("folded_pants", "hanging_shorts", "folded_square"),
    "stacked_multi": ("stacked_multi", "folded_square", "folded_pants"),
    "closeup_detail": ("closeup_detail", "folded_square", "hanging_top"),
}

# D65 sRGB -> CIE Lab constants
_M_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0
_SRGB_U8_NORM = np.arange(256, dtype=np.float64) / 255.0
_SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8_NORM <= 0.04045,
    _SRGB_U8_NORM / 12.92,
    np.power((_SRGB_U8_NORM + 0.055) / 1.055, 2.4),
)

_BJ_TZ = dt.timezone(dt.timedelta(hours=8))
_USER_PATH_PATTERNS = (
    re.compile(r"(?i)[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s'\":<>|]+"),
    re.compile(r"/(?:home|Users)/[^/\s'\":<>|]+"),
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)(sk-[a-z0-9_\-]{12,})"),
    re.compile(r"(?i)(gh[pousr]_[a-z0-9]{16,})"),
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
)


def _now_iso() -> str:
    return dt.datetime.now(_BJ_TZ).isoformat(timespec="seconds")


def redact_text(value: Any) -> str:
    text = str(value if value is not None else "")
    for pat in _USER_PATH_PATTERNS:
        text = pat.sub("[REDACTED_PATH]", text)
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


def redact_label(raw: Any) -> str:
    text = redact_text(raw).strip()
    return text or "sample"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Windows cloud placeholder & symlink / NTFS junction safety guards
# ---------------------------------------------------------------------------
def is_cloud_placeholder(st: os.stat_result) -> bool:
    """Return True if Windows lstat indicates an unhydrated cloud-only placeholder."""
    attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(attrs & OFFLINE_ATTR_MASK)


def _is_cfapi_tag(tag: int) -> bool:
    return tag != 0 and ((tag & CFAPI_REPARSE_TAG_MASK) == CFAPI_REPARSE_TAG_BASE)


def is_dangerous_reparse_or_symlink(path: Path, st: os.stat_result | None = None) -> bool:
    """Block symlinks and NTFS junctions/reparse points (allowing benign CFAPI hydrated tags)."""
    try:
        info = st if st is not None else os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(info.st_mode):
        return True
    attrs = int(getattr(info, "st_file_attributes", 0) or 0)
    tag = int(getattr(info, "st_reparse_tag", 0) or 0)
    if tag in (IO_REPARSE_TAG_SYMLINK, IO_REPARSE_TAG_MOUNT_POINT):
        return True
    if attrs & FILE_ATTRIBUTE_REPARSE_POINT:
        if tag != 0 and _is_cfapi_tag(tag):
            return False
        return True
    return False


def _has_unsafe_dir_reparse(path: Path) -> bool:
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.lexists(abs_p) and is_dangerous_reparse_or_symlink(abs_p):
        return True
    return False


def discover_images(
    roots: Sequence[Path | str],
    *,
    max_files: int = 0,
    hydrated_only: bool = True,
    skip_internal_dirs: bool = False,
    stratify: bool = False,
) -> tuple[list[Path], dict[str, int]]:
    """Safely discover image files using lstat BEFORE opening any file."""
    stats = {
        "skipped_offline": 0,
        "skipped_reparse": 0,
        "skipped_dot_underscore": 0,
        "skipped_internal": 0,
    }
    collected: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def _consider_file(p: Path, bucket: str) -> None:
        if p.name.startswith("._"):
            stats["skipped_dot_underscore"] += 1
            return
        if p.suffix.lower() not in SUPPORTED_EXTS:
            return
        try:
            st = os.lstat(p)
        except OSError:
            return
        if is_dangerous_reparse_or_symlink(p, st):
            stats["skipped_reparse"] += 1
            return
        if not stat.S_ISREG(st.st_mode):
            return
        if hydrated_only and is_cloud_placeholder(st):
            stats["skipped_offline"] += 1
            return
        if st.st_size <= 0 or st.st_size > MAX_FILE_BYTES:
            return
        key = os.path.normcase(os.path.realpath(os.path.abspath(str(p))))
        if key in seen:
            return
        seen.add(key)
        collected.append((bucket, p))

    for root_raw in roots:
        root = Path(root_raw)
        if not os.path.lexists(root):
            continue
        try:
            rst = os.lstat(root)
        except OSError:
            continue
        if is_dangerous_reparse_or_symlink(root, rst):
            stats["skipped_reparse"] += 1
            continue
        if stat.S_ISREG(rst.st_mode):
            _consider_file(root, root.parent.name or "root")
            continue
        if not stat.S_ISDIR(rst.st_mode):
            continue

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            rel_parts = dp.relative_to(root).parts if dp != root else ()
            bucket = rel_parts[0] if rel_parts else (root.name or "root")

            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname.startswith("._"):
                    stats["skipped_dot_underscore"] += 1
                    continue
                if skip_internal_dirs and dname in SKIP_INTERNAL_DIRS:
                    stats["skipped_internal"] += 1
                    continue
                sub = dp / dname
                try:
                    dst = os.lstat(sub)
                except OSError:
                    continue
                if is_dangerous_reparse_or_symlink(sub, dst):
                    stats["skipped_reparse"] += 1
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                _consider_file(dp / fname, bucket)

    if max_files > 0 and len(collected) > max_files:
        if stratify:
            buckets: dict[str, list[Path]] = defaultdict(list)
            for b, p in sorted(collected, key=lambda x: (x[0], str(x[1]))):
                buckets[b].append(p)
            bkeys = sorted(buckets.keys())
            picked: list[Path] = []
            idx_map = {k: 0 for k in bkeys}
            while len(picked) < max_files:
                progressed = False
                for k in bkeys:
                    i = idx_map[k]
                    if i < len(buckets[k]):
                        picked.append(buckets[k][i])
                        idx_map[k] = i + 1
                        progressed = True
                        if len(picked) >= max_files:
                            break
                if not progressed:
                    break
            return picked, stats
        return [p for _, p in sorted(collected, key=lambda x: str(x[1]))[:max_files]], stats

    return [p for _, p in sorted(collected, key=lambda x: str(x[1]))], stats


def find_companion_cr2(img_path: Path) -> Path | None:
    """Find case-insensitive same-stem .cr2/.CR2 file in the same directory without reading it."""
    stem_low = img_path.stem.lower()
    parent = img_path.parent
    try:
        for child in parent.iterdir():
            if child.name.startswith("._"):
                continue
            if child.stem.lower() == stem_low and child.suffix.lower() == ".cr2":
                try:
                    st = os.lstat(child)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and not is_dangerous_reparse_or_symlink(child, st):
                    return child
    except OSError:
        return None
    return None


# ---------------------------------------------------------------------------
# Fast pure-NumPy image & morphology utilities
# ---------------------------------------------------------------------------
def _safe_open_rgb(path_or_img: Path | Image.Image, max_side: int = 256) -> tuple[np.ndarray, int, int]:
    """Safely load an image with EXIF transpose and return (resized_rgb_u8, orig_w, orig_h)."""
    if isinstance(path_or_img, Image.Image):
        im = ImageOps.exif_transpose(path_or_img)
        orig_w, orig_h = int(im.width), int(im.height)
        rgb_im = _to_rgb_pil(im)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path_or_img) as raw:
                im = ImageOps.exif_transpose(raw)
                orig_w, orig_h = int(im.width), int(im.height)
                if orig_w < 1 or orig_h < 1 or orig_w * orig_h > MAX_IMAGE_PIXELS:
                    raise ValueError(f"Unsupported image dimensions: {orig_w}x{orig_h}")
                rgb_im = _to_rgb_pil(im)

    w, h = int(rgb_im.width), int(rgb_im.height)
    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale < 1.0:
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        rgb_im = rgb_im.resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(rgb_im, dtype=np.uint8), orig_w, orig_h


def _to_rgb_pil(im: Image.Image) -> Image.Image:
    mode = im.mode
    if mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
        mode = "RGBA"
    if mode in ("RGBA", "LA", "RGBa", "La", "PA"):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    if mode == "RGB":
        return im.copy()
    return im.convert("RGB")


def _rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    lin = _SRGB_TO_LIN_LUT[rgb_u8]
    xyz = np.tensordot(lin, _M_RGB_TO_XYZ.T, axes=([2], [0]))
    xyz_n = xyz / _D65_WHITE
    f = np.where(
        xyz_n > _LAB_EPS,
        np.cbrt(np.maximum(xyz_n, 0.0)),
        (_LAB_KAPPA * xyz_n + 16.0) / 116.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _rgb_to_hsv_sv(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = rgb_u8.astype(np.float64) / 255.0
    cmax = f.max(axis=-1)
    cmin = f.min(axis=-1)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return sat, cmax


def _separable_max_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask, ((radius, radius), (0, 0)), mode="edge")
    v = p[radius : radius + h].copy()
    for d in range(1, radius + 1):
        v |= p[radius - d : radius - d + h]
        v |= p[radius + d : radius + d + h]
    p2 = np.pad(v, ((0, 0), (radius, radius)), mode="edge")
    out = p2[:, radius : radius + w].copy()
    for d in range(1, radius + 1):
        out |= p2[:, radius - d : radius - d + w]
        out |= p2[:, radius + d : radius + d + w]
    return out


def _separable_min_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    return ~_separable_max_bool(~mask, radius)


def _sobel_xy(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.pad(arr, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    return gx, gy, np.hypot(gx, gy)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9 or not math.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float64)
    return (vec / norm).astype(np.float64)


# ---------------------------------------------------------------------------
# Foreground segmentation, cleanliness score & pose feature extraction
# ---------------------------------------------------------------------------
def _estimate_bg_corners(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dominant studio backdrop Lab values from 4 inset corners (robust to 1 noisy corner)."""
    h, w = lab.shape[:2]
    iy = max(1, int(h * 0.04))
    ix = max(1, int(w * 0.04))
    pw = max(6, min(14, w // 12))
    ph = max(6, min(14, h // 12))
    patches = [
        lab[iy : iy + ph, ix : ix + pw].reshape(-1, 3),
        lab[iy : iy + ph, max(0, w - ix - pw) : w - ix].reshape(-1, 3),
        lab[max(0, h - iy - ph) : h - iy, ix : ix + pw].reshape(-1, 3),
        lab[max(0, h - iy - ph) : h - iy, max(0, w - ix - pw) : w - ix].reshape(-1, 3),
    ]
    meds = np.array([np.median(p, axis=0) for p in patches], dtype=np.float64)
    # Pairwise distance sum to find consensus corners (ignores up to 1 outlier corner)
    dists = np.sqrt(np.sum((meds[:, None, :] - meds[None, :, :]) ** 2, axis=-1))
    dist_sums = dists.sum(axis=1)
    order = np.argsort(dist_sums)
    keep = meds[order[:3]]
    anchor = meds[order[0]]
    clean_corners = [c for c in meds if float(np.linalg.norm(c - anchor)) < 18.0]
    if not clean_corners:
        clean_corners = list(keep[:2])
    bg_arr = np.array(clean_corners, dtype=np.float64)
    # Compute internal background noise estimate from the cleanest corner patch
    p0 = patches[int(order[0])]
    bg_noise = float(np.percentile(np.linalg.norm(p0 - anchor, axis=-1), 85))
    return bg_arr, np.array([bg_noise], dtype=np.float64)


def _segment_foreground(lab: np.ndarray) -> tuple[np.ndarray, float, dict[str, Any]]:
    h, w = lab.shape[:2]
    bg_corners, bg_noise_arr = _estimate_bg_corners(lab)
    bg_noise = float(bg_noise_arr[0])

    # Minimum Euclidean Lab distance to any consensus studio background color
    diff_sq = np.sum((lab[:, :, None, :] - bg_corners[None, None, :, :]) ** 2, axis=-1)
    de_map = np.sqrt(np.min(diff_sq, axis=-1))

    # Adaptive threshold handling white, light-gray, dark-slate, and textured studio boards
    thresh = max(10.0, min(28.0, bg_noise * 1.8 + 7.5))
    raw_fg = de_map > thresh

    # Morphological cleanup: close small seam holes, open stray pixel specks
    closed = _separable_min_bool(_separable_max_bool(raw_fg, 2), 2)
    fg = _separable_max_bool(_separable_min_bool(closed, 2), 2)

    # Outer 6% border stray clutter before focusing bbox
    my = max(2, int(h * 0.06))
    mx = max(2, int(w * 0.06))
    outer_mask = np.ones((h, w), dtype=bool)
    outer_mask[my : h - my, mx : w - mx] = False
    outer_fg_ratio = float(np.mean(fg[outer_mask])) if np.any(outer_mask) else 0.0

    # If the frame is almost entirely covered or empty, return gracefully
    fg_count = int(np.count_nonzero(fg))
    if fg_count < 24:
        # Retry with lower threshold against global median border
        fallback_thr = max(6.0, float(np.percentile(de_map, 70)))
        fg = de_map > fallback_thr
        fg_count = int(np.count_nonzero(fg))

    # Exclude thin isolated border specks when computing garment bbox via row/col occupancy
    row_occ = fg.mean(axis=1)
    col_occ = fg.mean(axis=0)
    ys = np.flatnonzero(row_occ > 0.025)
    xs = np.flatnonzero(col_occ > 0.025)
    if ys.size == 0 or xs.size == 0:
        ys = np.flatnonzero(fg.any(axis=1))
        xs = np.flatnonzero(fg.any(axis=0))
    if ys.size == 0 or xs.size == 0:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1

    # Background uniformity in outer frame helps separate studio shots from full-bleed closeups
    _, _, outer_gmag = _sobel_xy(lab[..., 0])
    bg_luma_std = float(np.std(lab[outer_mask, 0])) if np.any(outer_mask) else 0.0
    outer_grad_mean = float(np.mean(outer_gmag[outer_mask])) if np.any(outer_mask) else 0.0
    bg_de_p50 = float(np.percentile(de_map[outer_mask], 50)) if np.any(outer_mask) else 0.0
    corners_spread = float(np.max(np.linalg.norm(bg_corners - bg_corners[0], axis=-1)))

    meta = {
        "bbox": (x0, y0, x1, y1),
        "bg_luma_std": bg_luma_std,
        "outer_grad_mean": outer_grad_mean,
        "bg_de_p50": bg_de_p50,
        "corners_spread": corners_spread,
        "outer_fg_ratio": outer_fg_ratio,
        "de_thresh": round(thresh, 2),
    }
    return fg, float(fg_count) / float(h * w), meta


def _compute_cleanliness(rgb_u8: np.ndarray, lab: np.ndarray) -> tuple[float, float, dict[str, float]]:
    """
    Estimate promotional overlay / text clutter ("牛皮癣") in perimeter/corner bands.
    Clean studio apparel photos score high (>= 0.65); promo-heavy images score low (< 0.45).
    """
    h, w = lab.shape[:2]
    L = lab[..., 0]
    sat, val = _rgb_to_hsv_sv(rgb_u8)
    gx, gy, gmag = _sobel_xy(L)

    bh = max(12, int(h * 0.22))
    bw = max(12, int(w * 0.22))
    border_band = np.zeros((h, w), dtype=bool)
    border_band[:bh, :] = True
    border_band[h - bh :, :] = True

    corner_band = np.zeros((h, w), dtype=bool)
    corner_band[:bh, :bw] = True
    corner_band[:bh, w - bw :] = True
    corner_band[h - bh :, :bw] = True
    corner_band[h - bh :, w - bw :] = True

    zone = border_band | corner_band

    # 1) High-contrast stroke transition density (promo text / price digits)
    strong_edge = (gmag > 22.0) & zone
    # Alternating polarity transitions horizontally along rows
    dL_h = np.diff(L, axis=1)
    stroke_x = (np.abs(dL_h) > 24.0) & zone[:, 1:]
    row_transitions = stroke_x.mean(axis=1)
    top_bot_idx = np.concatenate([np.arange(0, bh), np.arange(h - bh, h)])
    # A clean garment has sparse or single-pair edges; dense text lines have many transitions per row
    dense_text_rows = float(np.mean(row_transitions[top_bot_idx] > 0.08))
    stroke_density = float(np.mean(strong_edge))
    border_text_density = float(np.clip(dense_text_rows * 1.45 + stroke_density * 2.2, 0.0, 1.0))

    # 2) Vividly saturated promo sticker/badge pixels in outer corner & border strips
    promo_badge_px = (sat > 0.55) & (val > 0.35) & zone
    # Boost classic e-commerce promo sticker hues (bright red/orange/yellow/magenta badges)
    R = rgb_u8[..., 0].astype(np.float64)
    G = rgb_u8[..., 1].astype(np.float64)
    B = rgb_u8[..., 2].astype(np.float64)
    hot_sticker = ((R > 195) & (G < 110) & (B < 110)) | ((R > 210) & (G > 175) & (B < 95))
    corner_sat = float(np.mean(promo_badge_px[corner_band]))
    zone_sat = float(np.mean(promo_badge_px[zone]))
    hot_frac = float(np.mean((hot_sticker & zone)[zone]))
    border_promo_sat = float(np.clip(corner_sat * 2.2 + zone_sat * 1.6 + hot_frac * 3.0, 0.0, 1.0))

    # 3) Horizontal full-width promo ribbon / price banner bars in top or bottom 22%
    # Detect rows with high saturation or sharp horizontal luminance edge spanning >55% width
    ribbon_rows = (
        (sat.mean(axis=1) > 0.38)
        | ((np.abs(gy) > 20.0).mean(axis=1) > 0.55)
    )
    banner_frac = float(np.mean(ribbon_rows[top_bot_idx]))
    banner_bar_score = float(np.clip(banner_frac * 3.2, 0.0, 1.0))

    clutter = float(np.clip(0.45 * border_text_density + 0.35 * border_promo_sat + 0.20 * banner_bar_score, 0.0, 1.0))
    clean = float(np.clip(1.0 - clutter, 0.0, 1.0))
    return round(clean, 4), round(clutter, 4), {
        "border_text_density": round(border_text_density, 4),
        "border_promo_sat": round(border_promo_sat, 4),
        "banner_bar_score": round(banner_bar_score, 4),
    }


def _compute_multi_color_score(rgb_u8: np.ndarray, fg_crop: np.ndarray, lab_crop: np.ndarray) -> float:
    """Measure horizontal/vertical distinct color band layering typical of stacked_multi garments."""
    ch, cw = fg_crop.shape
    if ch < 12 or cw < 12 or int(np.count_nonzero(fg_crop)) < 64:
        return 0.0

    # Quantize row-wise median Lab colors across foreground rows
    row_labs: list[np.ndarray] = []
    for y in range(0, ch, max(1, ch // 24)):
        rm = fg_crop[y]
        if int(np.count_nonzero(rm)) >= max(4, int(cw * 0.25)):
            row_labs.append(np.median(lab_crop[y, rm], axis=0))
    if len(row_labs) < 4:
        return 0.0
    rl = np.array(row_labs, dtype=np.float64)
    # Count significant Lab color jumps along the vertical stack axis
    step_de = np.linalg.norm(np.diff(rl, axis=0), axis=-1)
    big_jumps = int(np.count_nonzero(step_de > 18.0))
    # Count distinct Lab clusters via simple greedy quantization
    clusters: list[np.ndarray] = []
    for vec in rl:
        if all(float(np.linalg.norm(vec - c)) > 20.0 for c in clusters):
            clusters.append(vec)
    n_clusters = len(clusters)

    # Also measure overall foreground color dispersion so solid-color garments stay low
    fg_pixels = lab_crop[fg_crop]
    chroma_spread = float(np.std(fg_pixels[:, 1]) + np.std(fg_pixels[:, 2]))
    luma_spread = float(np.std(fg_pixels[:, 0]))
    score = 0.0
    if n_clusters >= 3 and big_jumps >= 2:
        score = min(1.0, (n_clusters - 1) / 4.0 * 0.65 + (big_jumps / 5.0) * 0.35)
    elif n_clusters >= 3 and (chroma_spread > 18.0 or luma_spread > 22.0):
        score = min(0.85, (n_clusters - 1) / 4.5)
    return round(float(score), 4)


def _compute_shape_and_color_vectors(
    fg_crop: np.ndarray,
    lab_crop: np.ndarray,
    rgb_crop: np.ndarray,
) -> tuple[list[float], list[float], str]:
    ch, cw = fg_crop.shape
    # 1) 24-bin contour radial profile relative to mask centroid
    ys, xs = np.nonzero(fg_crop)
    radial = np.zeros(24, dtype=np.float64)
    if ys.size >= 8:
        cy = float(ys.mean())
        cx = float(xs.mean())
        dy = (ys - cy) / max(1.0, ch * 0.5)
        dx = (xs - cx) / max(1.0, cw * 0.5)
        angs = np.arctan2(dy, dx)  # [-pi, pi]
        rads = np.hypot(dx, dy)
        bins = np.clip(((angs + math.pi) / (2.0 * math.pi) * 24.0).astype(np.int32), 0, 23)
        for b in range(24):
            sel = rads[bins == b]
            if sel.size > 0:
                radial[b] = float(np.percentile(sel, 92))
        radial = _l2_normalize(radial)

    # 2) 4x4 bbox occupancy grid (16 dims)
    grid = np.zeros(16, dtype=np.float64)
    for gy in range(4):
        y0 = int(gy * ch / 4)
        y1 = max(y0 + 1, int((gy + 1) * ch / 4))
        for gx in range(4):
            x0 = int(gx * cw / 4)
            x1 = max(x0 + 1, int((gx + 1) * cw / 4))
            grid[gy * 4 + gx] = float(np.mean(fg_crop[y0:y1, x0:x1]))
    grid = _l2_normalize(grid)

    # 3) 8-bin simplified orientation histogram (HOG) inside bbox
    L_crop = lab_crop[..., 0]
    gx_arr, gy_arr, gmag = _sobel_xy(L_crop)
    ori = (np.arctan2(gy_arr, gx_arr) + math.pi) % math.pi  # unsigned [0, pi)
    hbins = np.clip((ori / math.pi * 8.0).astype(np.int32), 0, 7)
    hog = np.zeros(8, dtype=np.float64)
    fg_mag = gmag * fg_crop.astype(np.float64)
    for b in range(8):
        hog[b] = float(np.sum(fg_mag[hbins == b]))
    hog = _l2_normalize(hog)

    # Weighted 48-dim shape embedding
    shape_vec = _l2_normalize(np.concatenate([radial * 1.1, grid * 1.0, hog * 0.7]))

    # 4) 12-dim compact color vector (foreground Lab means/stds + 6 coarse RGB/HSV bins)
    fg_rgb = rgb_crop[fg_crop] if np.any(fg_crop) else rgb_crop.reshape(-1, 3)
    fg_lab = lab_crop[fg_crop] if np.any(fg_crop) else lab_crop.reshape(-1, 3)
    med_rgb = np.median(fg_rgb, axis=0)
    dom_hex = f"#{int(round(med_rgb[0])):02X}{int(round(med_rgb[1])):02X}{int(round(med_rgb[2])):02X}"

    sat, val = _rgb_to_hsv_sv(rgb_crop)
    fg_sat = sat[fg_crop] if np.any(fg_crop) else sat.ravel()
    fg_val = val[fg_crop] if np.any(fg_crop) else val.ravel()
    l_hist, _ = np.histogram(fg_lab[:, 0], bins=3, range=(0.0, 100.0), density=False)
    s_hist, _ = np.histogram(fg_sat, bins=3, range=(0.0, 1.0), density=False)
    color_raw = np.array(
        [
            float(np.mean(fg_lab[:, 0])) / 100.0,
            float(np.mean(fg_lab[:, 1]) + 128.0) / 256.0,
            float(np.mean(fg_lab[:, 2]) + 128.0) / 256.0,
            float(np.std(fg_lab[:, 0])) / 50.0,
            float(np.mean(fg_sat)),
            float(np.mean(fg_val)),
            *(l_hist.astype(np.float64) / max(1.0, float(l_hist.sum()))),
            *(s_hist.astype(np.float64) / max(1.0, float(s_hist.sum()))),
        ],
        dtype=np.float64,
    )
    color_vec = _l2_normalize(color_raw)
    return [round(float(x), 6) for x in shape_vec], [round(float(x), 6) for x in color_vec], dom_hex


def classify_pose(metrics: dict[str, Any]) -> tuple[str, float]:
    """Classify apparel pose into 1 of 6 labels from pure geometric/color metrics."""
    aspect = float(metrics["aspect_ratio"])
    fill_ratio = float(metrics["fill_ratio"])
    solidity = float(metrics["solidity"])
    sym = float(metrics["symmetry"])
    top_bot = float(metrics["top_to_bottom_width_ratio"])
    split_ratio = float(metrics["bottom_split_ratio"])
    borders_touched = int(metrics["borders_touched"])
    multi_color = float(metrics["multi_color_score"])
    texture_energy = float(metrics["texture_energy"])
    bg_uniform = float(metrics["bg_luma_std"])
    outer_grad_mean = float(metrics.get("outer_grad_mean", 0.0))

    scores: dict[str, float] = {k: 0.15 for k in POSE_LABELS}

    # 1) closeup_detail: garment fills frame & touches >=3 borders or full-bleed textured border
    if borders_touched >= 4 or (outer_grad_mean >= 5.0 and bg_uniform >= 10.0 and texture_energy >= 6.0):
        scores["closeup_detail"] += 1.20 + min(0.35, max(texture_energy, outer_grad_mean) * 0.02)
    elif borders_touched >= 3 and fill_ratio >= 0.78:
        scores["closeup_detail"] += 0.90 + min(0.30, texture_energy * 0.03)
    elif fill_ratio >= 0.88:
        scores["closeup_detail"] += 0.78

    # 2) stacked_multi: compact rectangular stack with >=3 distinct layered colors
    if multi_color >= 0.45 and fill_ratio < 0.82:
        scores["stacked_multi"] += 0.72 + multi_color * 0.45
        if solidity >= 0.70 and 0.68 <= aspect <= 1.75:
            scores["stacked_multi"] += 0.25

    # 3) hanging_shorts: clear central bottom leg split & compact height (aspect >= 0.68)
    if split_ratio >= 0.25 and aspect >= 0.68 and borders_touched <= 2:
        scores["hanging_shorts"] += 0.75 + min(0.35, split_ratio * 0.55)
        if sym >= 0.65:
            scores["hanging_shorts"] += 0.15

    # 4) folded_pants: tall elongated silhouette (aspect < 0.68), optionally with leg split
    if aspect < 0.68 and fill_ratio < 0.84:
        scores["folded_pants"] += 0.68 + min(0.30, (0.68 - aspect) * 0.9)
        if split_ratio >= 0.20:
            scores["folded_pants"] += 0.25
        if top_bot < 1.25:
            scores["folded_pants"] += 0.12

    # 5) hanging_top: T-shirt/shirt silhouette (wide upper sleeves vs narrower hem, lower solidity)
    if top_bot >= 1.18 and split_ratio < 0.25 and aspect >= 0.62 and fill_ratio < 0.84:
        scores["hanging_top"] += 0.70 + min(0.35, (top_bot - 1.10) * 0.65)
        if solidity <= 0.78:
            scores["hanging_top"] += 0.20
    elif solidity < 0.68 and split_ratio < 0.20 and aspect >= 0.65 and fill_ratio < 0.82:
        scores["hanging_top"] += 0.62

    # 6) folded_square: clean high-solidity rectangular flat-lay, uniform color
    if solidity >= 0.80 and split_ratio < 0.18 and multi_color < 0.45 and fill_ratio < 0.82:
        if 0.68 <= aspect <= 1.65:
            scores["folded_square"] += 0.76 + (solidity - 0.78) * 0.9
            if abs(top_bot - 1.0) <= 0.20:
                scores["folded_square"] += 0.18
            if bg_uniform < 12.0:
                scores["folded_square"] += 0.06

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_label, best_score = ordered[0]
    second_score = ordered[1][1]
    margin = max(0.0, best_score - second_score)
    conf = float(np.clip(0.50 + margin * 0.65, 0.35, 0.99))
    return best_label, round(conf, 4)


def _compute_tilt_deg(fg_crop: np.ndarray) -> float:
    ys, xs = np.nonzero(fg_crop)
    if ys.size < 20:
        return 0.0
    dy = ys.astype(np.float64) - float(ys.mean())
    dx = xs.astype(np.float64) - float(xs.mean())
    mu20 = float(np.mean(dx * dx))
    mu02 = float(np.mean(dy * dy))
    mu11 = float(np.mean(dx * dy))
    if abs(mu20 - mu02) < 1e-6 and abs(mu11) < 1e-6:
        return 0.0
    angle = 0.5 * math.degrees(math.atan2(2.0 * mu11, mu20 - mu02))
    # Map principal axis deviation relative to nearest 0/90 axis into [-45, 45]
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0
    # Ignore weak tilt on near-isotropic shapes (circles/squares)
    eig_ratio = abs(mu20 - mu02) / max(1e-6, mu20 + mu02)
    if eig_ratio < 0.06 and abs(mu11) / max(1e-6, mu20 + mu02) < 0.04:
        return 0.0
    return round(angle, 2)


def _build_preprocess_advice(
    pose_label: str,
    tilt_deg: float,
    outer_fg_ratio: float,
    borders_touched: int,
) -> dict[str, Any]:
    suggested_rotate = -round(tilt_deg, 1) if abs(tilt_deg) >= 2.5 and abs(tilt_deg) <= 25.0 else 0.0
    if pose_label == "closeup_detail":
        suggested_crop_pct = 0.0
    elif outer_fg_ratio >= 0.10:
        suggested_crop_pct = 5.0
    elif outer_fg_ratio >= 0.04:
        suggested_crop_pct = 3.0
    else:
        suggested_crop_pct = 0.0

    preset = POSE_PRESET_MAP.get(pose_label, "studio_shadow")
    notes: list[str] = []
    if suggested_rotate != 0.0:
        notes.append(f"主体轻微倾斜 ({tilt_deg:+.1f}°)，建议预旋转 {suggested_rotate:+.1f}° 拉正")
    if suggested_crop_pct > 0.0:
        notes.append(f"外框边缘存在杂物/反光干扰，建议四周安全预裁 {suggested_crop_pct:.0f}%")
    if borders_touched >= 3 and pose_label != "closeup_detail":
        notes.append("主体贴近画框边缘，精修时留意保持安全留白")
    if not notes:
        notes.append("构图端正干净，可直接进入精修流程")
    return {
        "recommended_preset": preset,
        "suggested_rotate_deg": suggested_rotate,
        "suggested_crop_margin_pct": suggested_crop_pct,
        "preprocess_notes": notes,
    }


def extract_features(path_or_img: Path | Image.Image, *, max_side: int = 256) -> dict[str, Any]:
    """Extract pose metrics, cleanliness score, embeddings, and retouch hints."""
    rgb_u8, orig_w, orig_h = _safe_open_rgb(path_or_img, max_side=max_side)
    h, w = rgb_u8.shape[:2]
    lab = _rgb_to_lab(rgb_u8)
    fg, fill_ratio, seg_meta = _segment_foreground(lab)
    x0, y0, x1, y1 = seg_meta["bbox"]
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    fg_crop = fg[y0:y1, x0:x1]
    lab_crop = lab[y0:y1, x0:x1]
    rgb_crop = rgb_u8[y0:y1, x0:x1]

    aspect_ratio = round(float(bw) / float(bh), 4)
    solidity = round(float(np.mean(fg_crop)), 4)

    # Left-right mirror symmetry IoU
    flipped = np.fliplr(fg_crop)
    inter = int(np.count_nonzero(fg_crop & flipped))
    union = int(np.count_nonzero(fg_crop | flipped))
    sym = round(float(inter) / float(max(1, union)), 4)

    # Upper vs lower row width ratio (distinguishes T-shirt sleeves from flat rectangles)
    row_widths = fg_crop.sum(axis=1).astype(np.float64)
    band_top = max(1, int(bh * 0.30))
    band_bot = max(1, int(bh * 0.30))
    top_w = float(np.mean(row_widths[:band_top]))
    bot_w = float(np.mean(row_widths[bh - band_bot :]))
    top_to_bottom = round(top_w / max(1.0, bot_w), 4)

    # Bottom central leg-split ratio (distinguishes shorts/pants legs from solid tops/squares)
    s_y0 = int(bh * 0.58)
    s_y1 = max(s_y0 + 1, int(bh * 0.96))
    c_x0 = int(bw * 0.28)
    c_x1 = max(c_x0 + 1, int(bw * 0.72))
    split_rows = 0
    total_check = max(1, s_y1 - s_y0)
    for ry in range(s_y0, s_y1):
        row = fg_crop[ry]
        left_has = bool(np.any(row[:c_x0]))
        right_has = bool(np.any(row[c_x1:]))
        mid_gap = float(np.mean(~row[c_x0:c_x1]))
        if left_has and right_has and mid_gap >= 0.35:
            split_rows += 1
    bottom_split_ratio = round(float(split_rows) / float(total_check), 4)

    # Borders touched (for closeup_detail detection)
    borders_touched = 0
    if float(np.mean(fg[:3, :])) > 0.25:
        borders_touched += 1
    if float(np.mean(fg[-3:, :])) > 0.25:
        borders_touched += 1
    if float(np.mean(fg[:, :3])) > 0.25:
        borders_touched += 1
    if float(np.mean(fg[:, -3:])) > 0.25:
        borders_touched += 1

    # Texture energy inside bbox
    _, _, gmag = _sobel_xy(lab_crop[..., 0])
    texture_energy = round(float(np.mean(gmag)), 3)

    multi_color_score = _compute_multi_color_score(rgb_crop, fg_crop, lab_crop)
    clean_score, clutter_score, clutter_detail = _compute_cleanliness(rgb_u8, lab)
    tilt_deg = _compute_tilt_deg(fg_crop)
    shape_vec, color_vec, dom_hex = _compute_shape_and_color_vectors(fg_crop, lab_crop, rgb_crop)

    metrics: dict[str, Any] = {
        "aspect_ratio": aspect_ratio,
        "fill_ratio": round(fill_ratio, 4),
        "solidity": solidity,
        "symmetry": sym,
        "top_to_bottom_width_ratio": top_to_bottom,
        "bottom_split_ratio": bottom_split_ratio,
        "borders_touched": borders_touched,
        "multi_color_score": multi_color_score,
        "texture_energy": texture_energy,
        "bg_luma_std": round(seg_meta["bg_luma_std"], 3),
        "outer_grad_mean": round(seg_meta["outer_grad_mean"], 3),
        "outer_fg_ratio": round(seg_meta["outer_fg_ratio"], 4),
        "tilt_angle_deg": tilt_deg,
        "clean_score": clean_score,
        "clutter_score": clutter_score,
        "clutter_detail": clutter_detail,
        "bbox_norm": [
            round(x0 / max(1, w), 4),
            round(y0 / max(1, h), 4),
            round(x1 / max(1, w), 4),
            round(y1 / max(1, h), 4),
        ],
    }
    pose_label, pose_conf = classify_pose(metrics)
    advice = _build_preprocess_advice(pose_label, tilt_deg, seg_meta["outer_fg_ratio"], borders_touched)

    return {
        "width": orig_w,
        "height": orig_h,
        "pose_label": pose_label,
        "pose_name": POSE_LABELS[pose_label],
        "pose_confidence": pose_conf,
        "clean_score": clean_score,
        "clutter_score": clutter_score,
        "dominant_hex": dom_hex,
        "metrics": metrics,
        "advice": advice,
        "shape_vec": shape_vec,
        "color_vec": color_vec,
    }


def make_thumbnail_data_uri(path: Path, max_side: int = 240, quality: int = 80) -> str:
    """Create inline base64 JPEG thumbnail data URI without modifying source file."""
    rgb_u8, _, _ = _safe_open_rgb(path, max_side=max_side)
    im = Image.fromarray(rgb_u8, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# SQLite WAL incremental reference index
# ---------------------------------------------------------------------------
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ref_images (
    path TEXT PRIMARY KEY,
    rel_path TEXT NOT NULL,
    bucket TEXT NOT NULL,
    filename TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    pose_label TEXT NOT NULL,
    pose_confidence REAL NOT NULL,
    clean_score REAL NOT NULL,
    clutter_score REAL NOT NULL,
    aspect_ratio REAL NOT NULL,
    fill_ratio REAL NOT NULL,
    solidity REAL NOT NULL,
    symmetry REAL NOT NULL,
    shape_vec TEXT NOT NULL,
    color_vec TEXT NOT NULL,
    dominant_hex TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ref_pose_clean ON ref_images(pose_label, clean_score DESC);
"""


def _strip_win_extended_prefix(raw: str) -> str:
    if raw.startswith(("\\\\?\\UNC\\", "\\\\?\\unc\\")):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def _connect_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    norm_in = _strip_win_extended_prefix(str(db_path))
    resolved = _strip_win_extended_prefix(os.path.realpath(os.path.abspath(norm_in))).replace("\\", "/")
    encoded = urllib.parse.quote(resolved, safe="/:")
    prefix = "file://" if encoded.startswith("/") else "file:///"
    uri = f"{prefix}{encoded}?mode=ro&immutable=0"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def index_references(
    ref_dir: Path | str,
    db_path: Path | str,
    *,
    max_files: int = 3000,
    hydrated_only: bool = True,
    include_internal_dirs: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(ref_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Reference directory not found: {redact_text(root)}")
    db = Path(db_path)
    if _has_unsafe_dir_reparse(db) or _has_unsafe_dir_reparse(db.parent):
        raise ValueError("Refusing to write SQLite DB through symlink or NTFS reparse point")
    db.parent.mkdir(parents=True, exist_ok=True)

    candidates, disc_stats = discover_images(
        [root],
        max_files=max_files,
        hydrated_only=hydrated_only,
        skip_internal_dirs=not include_internal_dirs,
        stratify=True,
    )

    conn = sqlite3.connect(str(db), timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.executescript(_SCHEMA_SQL)

        existing: dict[str, tuple[int, int]] = {}
        for row in conn.execute("SELECT path, mtime_ns, file_size FROM ref_images"):
            existing[str(row[0])] = (int(row[1]), int(row[2]))

        indexed = 0
        skipped_cached = 0
        failed = 0
        now_str = _now_iso()
        pose_dist: Counter[str] = Counter()

        for p in candidates:
            key_path = os.path.realpath(os.path.abspath(str(p)))
            try:
                st = os.lstat(p)
            except OSError:
                failed += 1
                continue
            if hydrated_only and is_cloud_placeholder(st):
                disc_stats["skipped_offline"] += 1
                continue
            prev = existing.get(key_path)
            if prev is not None and prev == (int(st.st_mtime_ns), int(st.st_size)):
                skipped_cached += 1
                continue
            try:
                feat = extract_features(p)
            except Exception:
                failed += 1
                continue
            try:
                rel = str(p.relative_to(root)).replace("\\", "/")
            except ValueError:
                rel = p.name
            bucket = rel.split("/", 1)[0] if "/" in rel else root.name
            m = feat["metrics"]
            conn.execute(
                """
                INSERT INTO ref_images (
                    path, rel_path, bucket, filename, mtime_ns, file_size,
                    width, height, pose_label, pose_confidence, clean_score, clutter_score,
                    aspect_ratio, fill_ratio, solidity, symmetry,
                    shape_vec, color_vec, dominant_hex, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    rel_path=excluded.rel_path,
                    bucket=excluded.bucket,
                    filename=excluded.filename,
                    mtime_ns=excluded.mtime_ns,
                    file_size=excluded.file_size,
                    width=excluded.width,
                    height=excluded.height,
                    pose_label=excluded.pose_label,
                    pose_confidence=excluded.pose_confidence,
                    clean_score=excluded.clean_score,
                    clutter_score=excluded.clutter_score,
                    aspect_ratio=excluded.aspect_ratio,
                    fill_ratio=excluded.fill_ratio,
                    solidity=excluded.solidity,
                    symmetry=excluded.symmetry,
                    shape_vec=excluded.shape_vec,
                    color_vec=excluded.color_vec,
                    dominant_hex=excluded.dominant_hex,
                    indexed_at=excluded.indexed_at
                """,
                (
                    key_path,
                    rel,
                    bucket,
                    p.name,
                    int(st.st_mtime_ns),
                    int(st.st_size),
                    int(feat["width"]),
                    int(feat["height"]),
                    str(feat["pose_label"]),
                    float(feat["pose_confidence"]),
                    float(feat["clean_score"]),
                    float(feat["clutter_score"]),
                    float(m["aspect_ratio"]),
                    float(m["fill_ratio"]),
                    float(m["solidity"]),
                    float(m["symmetry"]),
                    json.dumps(feat["shape_vec"]),
                    json.dumps(feat["color_vec"]),
                    str(feat["dominant_hex"]),
                    now_str,
                ),
            )
            indexed += 1
            pose_dist[str(feat["pose_label"])] += 1

        conn.commit()
        total_in_db = int(conn.execute("SELECT COUNT(*) FROM ref_images").fetchone()[0])
        db_pose_dist = {
            str(r[0]): int(r[1])
            for r in conn.execute("SELECT pose_label, COUNT(*) FROM ref_images GROUP BY pose_label ORDER BY COUNT(*) DESC")
        }
        avg_clean = float(conn.execute("SELECT COALESCE(AVG(clean_score), 0.0) FROM ref_images").fetchone()[0])
    finally:
        conn.close()

    return {
        "ok": True,
        "db_path": redact_text(str(db)),
        "ref_dir": redact_text(str(root)),
        "scanned_candidates": len(candidates),
        "indexed": indexed,
        "skipped_cached": skipped_cached,
        "failed": failed,
        "total_in_db": total_in_db,
        "avg_clean_score": round(avg_clean, 4),
        "pose_distribution": db_pose_dist,
        "newly_indexed_poses": dict(pose_dist),
        **disc_stats,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _load_refs_from_db(db_path: Path) -> list[dict[str, Any]]:
    conn = _connect_ro_sqlite(db_path)
    try:
        rows = conn.execute(
            """
            SELECT path, rel_path, bucket, filename, width, height,
                   pose_label, pose_confidence, clean_score, clutter_score,
                   shape_vec, color_vec, dominant_hex
            FROM ref_images
            """
        ).fetchall()
    finally:
        conn.close()

    refs: list[dict[str, Any]] = []
    for r in rows:
        sv = np.array(json.loads(r["shape_vec"]), dtype=np.float64)
        cv = np.array(json.loads(r["color_vec"]), dtype=np.float64)
        refs.append(
            {
                "path": str(r["path"]),
                "rel_path": str(r["rel_path"]),
                "bucket": str(r["bucket"]),
                "filename": str(r["filename"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
                "pose_label": str(r["pose_label"]),
                "pose_name": POSE_LABELS.get(str(r["pose_label"]), str(r["pose_label"])),
                "pose_confidence": float(r["pose_confidence"]),
                "clean_score": float(r["clean_score"]),
                "clutter_score": float(r["clutter_score"]),
                "dominant_hex": str(r["dominant_hex"]),
                "shape_vec": _l2_normalize(sv),
                "color_vec": _l2_normalize(cv),
            }
        )
    return refs


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _rank_candidates(
    query_feat: dict[str, Any],
    refs: list[dict[str, Any]],
    *,
    top_k: int = 3,
    min_clean_score: float = 0.5,
) -> list[dict[str, Any]]:
    q_pose = str(query_feat["pose_label"])
    q_shape = _l2_normalize(np.array(query_feat["shape_vec"], dtype=np.float64))
    q_color = _l2_normalize(np.array(query_feat["color_vec"], dtype=np.float64))

    def _score_pool(pool: list[dict[str, Any]], tier: str) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for ref in pool:
            shape_sim = max(0.0, _cosine_sim(q_shape, ref["shape_vec"]))
            color_sim = max(0.0, _cosine_sim(q_color, ref["color_vec"]))
            clean = float(ref["clean_score"])
            same_pose = ref["pose_label"] == q_pose
            # Weighted score: structure dominates, cleanliness suppresses promo clutter, color is tie-breaker
            match_score = 0.72 * shape_sim + 0.18 * clean + 0.10 * color_sim
            if same_pose:
                match_score += 0.15
            scored.append(
                {
                    "tier": tier,
                    "same_pose": same_pose,
                    "match_score": round(min(1.0, match_score / 1.15) if same_pose else match_score * 0.85, 4),
                    "shape_sim": round(shape_sim, 4),
                    "color_sim": round(color_sim, 4),
                    "clean_score": round(clean, 4),
                    "pose_label": ref["pose_label"],
                    "pose_name": ref["pose_name"],
                    "bucket": ref["bucket"],
                    "filename": ref["filename"],
                    "rel_path": ref["rel_path"],
                    "path": ref["path"],
                    "dominant_hex": ref["dominant_hex"],
                    "width": ref["width"],
                    "height": ref["height"],
                }
            )
        scored.sort(key=lambda x: (x["match_score"], x["clean_score"], x["shape_sim"]), reverse=True)
        return scored

    picked: list[dict[str, Any]] = []
    used_paths: set[str] = set()

    def _take(pool: list[dict[str, Any]], tier: str) -> None:
        if len(picked) >= top_k or not pool:
            return
        for cand in _score_pool(pool, tier):
            if cand["path"] in used_paths:
                continue
            used_paths.add(cand["path"])
            picked.append(cand)
            if len(picked) >= top_k:
                break

    same_clean = [r for r in refs if r["pose_label"] == q_pose and r["clean_score"] >= min_clean_score]
    compat_order = POSE_COMPAT.get(q_pose, (q_pose,))
    compat_clean = [
        r for r in refs if r["pose_label"] in compat_order[1:] and r["clean_score"] >= min_clean_score
    ]
    other_clean = [r for r in refs if r["pose_label"] not in compat_order and r["clean_score"] >= min_clean_score]
    same_any = [r for r in refs if r["pose_label"] == q_pose]
    all_any = list(refs)

    _take(same_clean, "same_pose_clean")
    _take(compat_clean, "compat_pose_clean")
    _take(other_clean, "other_pose_clean")
    _take(same_any, "same_pose_fallback")
    _take(all_any, "global_fallback")
    return picked


def _safe_write_text(out_path: Path, content: str) -> None:
    if _has_unsafe_dir_reparse(out_path) or _has_unsafe_dir_reparse(out_path.parent):
        raise ValueError(f"Refusing to write through symlink or NTFS reparse point: {redact_text(out_path)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, out_path)


def render_match_gallery_html(plan: dict[str, Any], *, embed_thumbs: bool = True) -> str:
    """
    Render self-contained deep slate-blue interactive HTML match gallery.
    Strict hygiene: zero #000000/#000/rgb(0,0,0), zero external CDN/URLs,
    zero setInterval, zero innerHTML/outerHTML/insertAdjacentHTML.
    """
    items = plan.get("items") if isinstance(plan.get("items"), list) else []
    pose_counts: Counter[str] = Counter()
    for it in items:
        if isinstance(it, dict):
            pose_counts[str(it.get("pose_label") or "unknown")] += 1

    tab_buttons = [
        f'<button type="button" class="filter-btn active" data-filter="all">全部 ({len(items)})</button>'
    ]
    for pkey, plabel in POSE_LABELS.items():
        cnt = pose_counts.get(pkey, 0)
        if cnt > 0:
            tab_buttons.append(
                f'<button type="button" class="filter-btn" data-filter="{html.escape(pkey, quote=True)}">'
                f"{html.escape(plabel)} ({cnt})</button>"
            )

    cards_html: list[str] = []
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        pose_key = str(it.get("pose_label") or "")
        pose_name = html.escape(str(it.get("pose_name") or POSE_LABELS.get(pose_key, pose_key)))
        fname = html.escape(redact_label(it.get("filename") or f"item_{idx + 1}"))
        cr2_badge = ""
        if it.get("cr2_filename"):
            cr2_badge = (
                f'<span class="badge cr2">CR2: {html.escape(redact_label(it["cr2_filename"]))}</span>'
            )
        adv = it.get("advice") if isinstance(it.get("advice"), dict) else {}
        preset = html.escape(str(adv.get("recommended_preset") or "studio_shadow"))
        notes = adv.get("preprocess_notes") if isinstance(adv.get("preprocess_notes"), list) else []
        notes_html = "".join(f"<li>{html.escape(redact_text(n))}</li>" for n in notes)

        raw_thumb = str(it.get("thumb_data_uri") or "")
        if not raw_thumb and embed_thumbs and it.get("_raw_abs_path"):
            try:
                raw_thumb = make_thumbnail_data_uri(Path(it["_raw_abs_path"]), max_side=320, quality=80)
            except Exception:
                raw_thumb = ""
        if raw_thumb.startswith("data:image/"):
            raw_img_tag = f'<img src="{html.escape(raw_thumb, quote=True)}" alt="{fname}">'
        else:
            raw_img_tag = '<div class="thumb-placeholder">无缩略图</div>'

        metrics = it.get("metrics") if isinstance(it.get("metrics"), dict) else {}
        meta_line = (
            f"{int(it.get('width', 0))}×{int(it.get('height', 0))} · "
            f"置信度 {float(it.get('pose_confidence', 0.0)):.2f} · "
            f"干净度 {float(it.get('clean_score', 0.0)):.2f} · "
            f"纵横比 {float(metrics.get('aspect_ratio', 0.0)):.2f}"
        )

        matches = it.get("matches") if isinstance(it.get("matches"), list) else []
        ref_cards: list[str] = []
        for rank, ref in enumerate(matches, start=1):
            if not isinstance(ref, dict):
                continue
            r_name = html.escape(redact_label(ref.get("filename") or f"ref_{rank}"))
            r_bucket = html.escape(redact_label(ref.get("bucket") or ""))
            r_pose = html.escape(str(ref.get("pose_name") or ""))
            r_score = float(ref.get("match_score", 0.0))
            r_shape = float(ref.get("shape_sim", 0.0))
            r_clean = float(ref.get("clean_score", 0.0))
            same_cls = "same" if ref.get("same_pose") else "compat"
            same_txt = "同造型" if ref.get("same_pose") else "近似造型"
            r_thumb = str(ref.get("thumb_data_uri") or "")
            if not r_thumb and embed_thumbs and ref.get("_abs_path"):
                try:
                    r_thumb = make_thumbnail_data_uri(Path(ref["_abs_path"]), max_side=220, quality=78)
                except Exception:
                    r_thumb = ""
            if r_thumb.startswith("data:image/"):
                r_img_tag = f'<img src="{html.escape(r_thumb, quote=True)}" alt="{r_name}">'
            else:
                r_img_tag = '<div class="thumb-placeholder">无缩略图</div>'
            ref_cards.append(
                f'<div class="ref-card">'
                f'  <div class="ref-img-wrap">{r_img_tag}<span class="rank-pill">#{rank}</span></div>'
                f'  <div class="ref-body">'
                f'    <div class="ref-title" title="{r_name}">{r_name}</div>'
                f'    <div class="ref-meta">{r_bucket}</div>'
                f'    <div class="ref-badges">'
                f'      <span class="badge {same_cls}">{same_txt} · {r_pose}</span>'
                f"    </div>"
                f'    <div class="ref-scores">'
                f"      <span>综合 {r_score:.2f}</span>"
                f"      <span>结构 {r_shape:.2f}</span>"
                f"      <span>干净 {r_clean:.2f}</span>"
                f"    </div>"
                f"  </div>"
                f"</div>"
            )
        if not ref_cards:
            ref_cards.append('<div class="empty-ref">未找到满足条件的参考图</div>')

        cards_html.append(
            f'<article class="pair-card" data-pose="{html.escape(pose_key, quote=True)}">'
            f'  <div class="raw-col">'
            f'    <div class="raw-img-wrap">{raw_img_tag}</div>'
            f'    <div class="raw-head">'
            f'      <span class="badge pose">{pose_name}</span>'
            f'      <span class="badge preset">预设 {preset}</span>'
            f"      {cr2_badge}"
            f"    </div>"
            f'    <div class="raw-title" title="{fname}">{fname}</div>'
            f'    <div class="raw-meta">{html.escape(meta_line)}</div>'
            f'    <ul class="raw-notes">{notes_html}</ul>'
            f"  </div>"
            f'  <div class="refs-col">{"".join(ref_cards)}</div>'
            f"</article>"
        )

    gen_at = html.escape(str(plan.get("generated_at") or _now_iso()))
    ref_total = int(plan.get("ref_db_total", 0))
    skipped_off = int(plan.get("skipped_offline", 0))
    min_clean = float(plan.get("min_clean_score", 0.5))

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>服装造型分类与参考图智能配对画册</title>
<style>
  :root {{
    --bg: #0f172a;
    --surface: #162033;
    --surface-2: #1e293b;
    --border: #334155;
    --text: #e8eef7;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 18px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    font-size: 13.5px;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #162033 0%, #1e293b 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }}
  .hero h1 {{ margin: 0 0 6px; font-size: 20px; color: var(--text); }}
  .hero p {{ margin: 0; font-size: 12.5px; color: var(--muted); }}
  .stats {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }}
  .stat-pill {{
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12px;
    color: var(--muted);
  }}
  .stat-pill strong {{ color: var(--accent); margin-left: 4px; }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }}
  .filter-btn {{
    appearance: none;
    background: var(--surface);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
    font-family: inherit;
    font-size: 12.5px;
    cursor: pointer;
  }}
  .filter-btn:hover {{ color: var(--text); border-color: var(--accent); }}
  .filter-btn.active {{
    background: rgba(56, 189, 248, 0.16);
    color: var(--accent);
    border-color: rgba(56, 189, 248, 0.5);
    font-weight: 600;
  }}
  .pair-card {{
    display: grid;
    grid-template-columns: 320px minmax(0, 1fr);
    gap: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 14px;
  }}
  .pair-card.is-hidden {{ display: none; }}
  .raw-img-wrap {{
    width: 100%;
    height: 220px;
    border-radius: 10px;
    overflow: hidden;
    background: var(--surface-2);
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .raw-img-wrap img, .ref-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .raw-head {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
  }}
  .raw-title {{
    margin-top: 8px;
    font-weight: 600;
    font-size: 13px;
    word-break: break-all;
  }}
  .raw-meta {{ margin-top: 3px; font-size: 11.5px; color: var(--muted); }}
  .raw-notes {{
    margin: 8px 0 0;
    padding-left: 16px;
    font-size: 11.5px;
    color: #cbd5e1;
  }}
  .refs-col {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    align-content: start;
  }}
  .ref-card {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .ref-img-wrap {{
    position: relative;
    height: 190px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .rank-pill {{
    position: absolute;
    top: 8px;
    left: 8px;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    background: rgba(15, 23, 42, 0.88);
    color: var(--accent);
    border: 1px solid var(--border);
  }}
  .ref-body {{ padding: 9px 10px; }}
  .ref-title {{
    font-size: 12px;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .ref-meta {{
    font-size: 11px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    margin-top: 2px;
  }}
  .ref-badges {{ margin-top: 6px; }}
  .ref-scores {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 10px;
    margin-top: 7px;
    font-size: 11px;
    color: #cbd5e1;
    font-family: Consolas, ui-monospace, monospace;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
  }}
  .badge.pose {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border-color: rgba(56, 189, 248, 0.4); }}
  .badge.preset {{ background: rgba(52, 211, 153, 0.14); color: var(--ok); border-color: rgba(52, 211, 153, 0.4); }}
  .badge.cr2 {{ background: rgba(251, 191, 36, 0.14); color: var(--warn); border-color: rgba(251, 191, 36, 0.4); }}
  .badge.same {{ background: rgba(52, 211, 153, 0.14); color: var(--ok); border-color: rgba(52, 211, 153, 0.35); }}
  .badge.compat {{ background: rgba(251, 191, 36, 0.14); color: var(--warn); border-color: rgba(251, 191, 36, 0.35); }}
  .thumb-placeholder {{ color: var(--muted); font-size: 12px; }}
  .empty-ref {{ color: var(--muted); font-size: 12px; padding: 14px; }}
  .footer {{ text-align: center; color: var(--muted); font-size: 11.5px; margin-top: 20px; }}
  @media (max-width: 980px) {{
    .pair-card {{ grid-template-columns: 1fr; }}
    .refs-col {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>服装造型分类与参考图智能配对画册</h1>
    <p>纯本地 Pillow + NumPy 造型识别与结构相似度检索 · 生成于 {gen_at} · 源目录严格只读</p>
    <div class="stats">
      <span class="stat-pill">匹配原片<strong>{len(items)}</strong></span>
      <span class="stat-pill">参考库总量<strong>{ref_total}</strong></span>
      <span class="stat-pill">干净度阈值<strong>{min_clean:.2f}</strong></span>
      <span class="stat-pill">跳过云端占位符<strong>{skipped_off}</strong></span>
      <span class="stat-pill" id="visibleCount">当前显示<strong>{len(items)}</strong></span>
    </div>
  </header>
  <nav class="filter-bar" aria-label="按服装造型筛选">
    {"".join(tab_buttons)}
  </nav>
  <main id="pairList">
    {"".join(cards_html)}
  </main>
  <footer class="footer">apparel-matcher v{VERSION} · Offline Self-Contained Gallery · Zero External CDN · Zero Pure Black</footer>
</div>
<script>
(function() {{
  var buttons = document.querySelectorAll(".filter-btn");
  var cards = document.querySelectorAll(".pair-card");
  var countEl = document.getElementById("visibleCount");
  for (var i = 0; i < buttons.length; i++) {{
    buttons[i].addEventListener("click", function(ev) {{
      var target = ev.currentTarget.getAttribute("data-filter");
      for (var j = 0; j < buttons.length; j++) {{
        buttons[j].classList.toggle("active", buttons[j] === ev.currentTarget);
      }}
      var shown = 0;
      for (var k = 0; k < cards.length; k++) {{
        var match = target === "all" || cards[k].getAttribute("data-pose") === target;
        cards[k].classList.toggle("is-hidden", !match);
        if (match) shown++;
      }}
      if (countEl) {{
        countEl.textContent = "当前显示 " + shown;
      }}
    }});
  }}
}})();
</script>
</body>
</html>
"""


def match_raw_images(
    raw_inputs: Sequence[Path | str],
    db_path: Path | str,
    out_dir: Path | str,
    *,
    limit: int = 20,
    top_k: int = 3,
    min_clean_score: float = 0.5,
    hydrated_only: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    db = Path(db_path)
    if not db.is_file():
        raise FileNotFoundError(f"Reference SQLite DB not found: {redact_text(db)}")
    out_p = Path(out_dir)
    if _has_unsafe_dir_reparse(out_p) or _has_unsafe_dir_reparse(out_p.parent):
        raise ValueError("Refusing to write output through symlink or NTFS reparse point")

    in_paths = [Path(x) for x in raw_inputs]
    out_norm = os.path.normcase(os.path.realpath(os.path.abspath(str(out_p))))
    for ip in in_paths:
        ip_dir = ip if ip.is_dir() else ip.parent
        ip_norm = os.path.normcase(os.path.realpath(os.path.abspath(str(ip_dir))))
        if ip_norm == out_norm:
            raise ValueError("Refusing to write match outputs into the input source directory")

    refs = _load_refs_from_db(db)
    raw_files, disc_stats = discover_images(
        in_paths,
        max_files=max(0, int(limit)),
        hydrated_only=hydrated_only,
        skip_internal_dirs=False,
        stratify=False,
    )

    items: list[dict[str, Any]] = []
    html_items: list[dict[str, Any]] = []
    failed = 0
    pose_dist: Counter[str] = Counter()

    for rf in raw_files:
        try:
            st = os.lstat(rf)
        except OSError:
            failed += 1
            continue
        if hydrated_only and is_cloud_placeholder(st):
            disc_stats["skipped_offline"] += 1
            continue
        try:
            feat = extract_features(rf)
        except Exception:
            failed += 1
            continue

        cr2 = find_companion_cr2(rf)
        matches = _rank_candidates(feat, refs, top_k=max(1, int(top_k)), min_clean_score=float(min_clean_score))
        pose_dist[str(feat["pose_label"])] += 1

        clean_matches = [
            {
                "tier": m["tier"],
                "same_pose": m["same_pose"],
                "match_score": m["match_score"],
                "shape_sim": m["shape_sim"],
                "color_sim": m["color_sim"],
                "clean_score": m["clean_score"],
                "pose_label": m["pose_label"],
                "pose_name": m["pose_name"],
                "bucket": m["bucket"],
                "filename": m["filename"],
                "rel_path": m["rel_path"],
                "path_redacted": redact_text(m["path"]),
                "dominant_hex": m["dominant_hex"],
                "width": m["width"],
                "height": m["height"],
            }
            for m in matches
        ]
        html_matches = [
            {**cm, "_abs_path": m["path"]} for cm, m in zip(clean_matches, matches)
        ]

        plan_item = {
            "filename": rf.name,
            "path_redacted": redact_text(rf),
            "cr2_filename": cr2.name if cr2 else None,
            "cr2_path_redacted": redact_text(cr2) if cr2 else None,
            "width": feat["width"],
            "height": feat["height"],
            "pose_label": feat["pose_label"],
            "pose_name": feat["pose_name"],
            "pose_confidence": feat["pose_confidence"],
            "clean_score": feat["clean_score"],
            "clutter_score": feat["clutter_score"],
            "dominant_hex": feat["dominant_hex"],
            "metrics": feat["metrics"],
            "advice": feat["advice"],
            "matches": clean_matches,
        }
        items.append(plan_item)
        html_items.append({**plan_item, "_raw_abs_path": str(rf), "matches": html_matches})

    plan = {
        "schema": "apparel-matcher/v1",
        "version": VERSION,
        "generated_at": _now_iso(),
        "ref_db_total": len(refs),
        "matched_count": len(items),
        "failed_count": failed,
        "top_k": int(top_k),
        "min_clean_score": float(min_clean_score),
        "hydrated_only": bool(hydrated_only),
        "pose_distribution": dict(pose_dist),
        **disc_stats,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "items": items,
    }
    html_plan = {**plan, "items": html_items}

    out_p.mkdir(parents=True, exist_ok=True)
    plan_path = out_p / "match_plan.json"
    gallery_path = out_p / "match_gallery.html"
    _safe_write_text(plan_path, json.dumps(plan, ensure_ascii=False, indent=2))
    _safe_write_text(gallery_path, render_match_gallery_html(html_plan, embed_thumbs=True))

    return {
        "ok": True,
        "plan_path": redact_text(plan_path),
        "gallery_path": redact_text(gallery_path),
        "plan_sha256": sha256_file(plan_path),
        "gallery_sha256": sha256_file(gallery_path),
        **{k: v for k, v in plan.items() if k != "items"},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apparel_matcher.py",
        description="Pure-local apparel pose classifier & reference image matcher (Pillow + NumPy).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index-refs", help="Incrementally index reference images into SQLite WAL.")
    p_idx.add_argument("ref_dir", help="Reference library root directory (read-only).")
    p_idx.add_argument("--db", required=True, help="Output SQLite database path.")
    p_idx.add_argument("--max-files", type=int, default=3000, help="Max reference files to index (0=unlimited).")
    p_idx.add_argument("--include-internal-dirs", action="store_true", help="Also scan _备份/_审核图 dirs.")
    p_idx.add_argument("--hydrated-only", action="store_true", default=True, help="Skip cloud-only placeholders (default on).")
    p_idx.add_argument("--include-offline", action="store_true", help="Allow scanning cloud-only placeholder files.")
    p_idx.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")

    p_m = sub.add_parser("match", help="Classify raw apparel photos and match Top-K clean same-pose references.")
    p_m.add_argument("raw_inputs", nargs="+", help="Raw image files or directories (read-only).")
    p_m.add_argument("--db", required=True, help="Reference SQLite database path.")
    p_m.add_argument("--out-dir", required=True, help="Output directory for match_plan.json and match_gallery.html.")
    p_m.add_argument("--limit", type=int, default=20, help="Max raw images to match (default: 20).")
    p_m.add_argument("--top-k", type=int, default=3, help="Top-K reference matches per image (default: 3).")
    p_m.add_argument("--min-clean-score", type=float, default=0.5, help="Minimum cleanliness score filter (default: 0.5).")
    p_m.add_argument("--hydrated-only", action="store_true", default=True, help="Skip cloud-only placeholders (default on).")
    p_m.add_argument("--include-offline", action="store_true", help="Allow scanning cloud-only placeholder files.")
    p_m.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")

    p_rep = sub.add_parser("report", help="Re-render match_gallery.html from an existing match_plan.json.")
    p_rep.add_argument("plan_json", help="Path to match_plan.json.")
    p_rep.add_argument("--out", required=True, help="Output HTML gallery path.")
    p_rep.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "index-refs":
            hydrated = False if args.include_offline else bool(args.hydrated_only)
            res = index_references(
                args.ref_dir,
                args.db,
                max_files=int(args.max_files),
                hydrated_only=hydrated,
                include_internal_dirs=bool(args.include_internal_dirs),
            )
            print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"[OK] indexed={res['indexed']} cached={res['skipped_cached']} total={res['total_in_db']} offline_skipped={res['skipped_offline']}")
            return 0

        if args.command == "match":
            hydrated = False if args.include_offline else bool(args.hydrated_only)
            res = match_raw_images(
                args.raw_inputs,
                args.db,
                args.out_dir,
                limit=int(args.limit),
                top_k=int(args.top_k),
                min_clean_score=float(args.min_clean_score),
                hydrated_only=hydrated,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"[OK] matched={res['matched_count']} refs={res['ref_db_total']} offline_skipped={res['skipped_offline']} gallery={res['gallery_path']}")
            return 0

        if args.command == "report":
            plan_path = Path(args.plan_json)
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            out_path = Path(args.out)
            html_doc = render_match_gallery_html(plan, embed_thumbs=False)
            _safe_write_text(out_path, html_doc)
            res = {"ok": True, "out": redact_text(out_path), "sha256": sha256_file(out_path), "items": len(plan.get("items", []))}
            print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"[OK] report saved -> {res['out']}")
            return 0
    except (ValueError, FileNotFoundError, sqlite3.Error, OSError) as exc:
        print(json.dumps({"ok": False, "error": redact_text(str(exc))}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
