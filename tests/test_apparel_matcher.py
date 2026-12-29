#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for apparel_matcher.py (22+ tests, zero real-dir mutation)."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import apparel_matcher as am


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_canvas(size: tuple[int, int] = (320, 320), bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    return Image.new("RGB", size, bg)


def _synth_hanging_top(color: tuple[int, int, int] = (72, 96, 132), bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    im = _make_canvas((320, 320), bg)
    d = ImageDraw.Draw(im)
    # Wide shoulders + extended sleeves + narrower torso hem
    d.polygon([(40, 72), (120, 44), (200, 44), (280, 72), (255, 134), (220, 118), (218, 286), (102, 286), (100, 118), (65, 134)], fill=color)
    # Small subtle neckline
    d.ellipse([136, 36, 184, 62], fill=bg)
    return im


def _synth_hanging_shorts(color: tuple[int, int, int] = (86, 104, 118), bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    im = _make_canvas((320, 320), bg)
    d = ImageDraw.Draw(im)
    # Waistband + two clearly split short legs
    d.rectangle([72, 82, 248, 165], fill=color)
    d.rectangle([72, 165, 140, 250], fill=color)
    d.rectangle([180, 165, 248, 250], fill=color)
    return im


def _synth_folded_square(color: tuple[int, int, int] = (102, 128, 112), bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    im = _make_canvas((320, 320), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([76, 72, 244, 248], fill=color)
    # Subtle fold crease
    d.line([(76, 160), (244, 160)], fill=(max(0, color[0] - 12), max(0, color[1] - 12), max(0, color[2] - 12)), width=2)
    return im


def _synth_folded_pants(color: tuple[int, int, int] = (54, 64, 80), bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    im = _make_canvas((320, 320), bg)
    d = ImageDraw.Draw(im)
    # Tall narrow folded trousers silhouette (aspect ~ 0.42)
    d.rectangle([108, 28, 212, 168], fill=color)
    d.rectangle([108, 168, 150, 294], fill=color)
    d.rectangle([170, 168, 212, 294], fill=color)
    return im


def _synth_stacked_multi(bg: tuple[int, int, int] = (242, 242, 240)) -> Image.Image:
    im = _make_canvas((320, 320), bg)
    d = ImageDraw.Draw(im)
    bands = [(40, 56, 78), (212, 198, 172), (146, 62, 68), (74, 118, 92)]
    y0 = 64
    for col in bands:
        d.rectangle([66, y0, 254, y0 + 48], fill=col)
        y0 += 48
    return im


def _synth_closeup_detail() -> Image.Image:
    yy, xx = np.mgrid[0:320, 0:320].astype(np.float64)
    # Full-bleed woven knit fabric closeup touching all 4 borders
    luma = 110.0 + 36.0 * np.sin(2.0 * np.pi * xx / 10.0) + 28.0 * np.cos(2.0 * np.pi * yy / 8.0)
    rgb = np.stack([luma - 8, luma, luma + 14], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _synth_cluttered_promo(base: Image.Image) -> Image.Image:
    im = base.copy()
    d = ImageDraw.Draw(im)
    # Heavy top & bottom promo banners
    d.rectangle([0, 0, 320, 56], fill=(225, 32, 32))
    d.rectangle([0, 264, 320, 320], fill=(250, 196, 20))
    # High-contrast alternating stroke blocks simulating promo text/badges in corners & banners
    for x in range(10, 310, 10):
        d.rectangle([x, 10, x + 4, 46], fill=(255, 255, 255))
        d.rectangle([x, 274, x + 4, 310], fill=(210, 20, 20))
    d.rectangle([6, 6, 86, 64], fill=(240, 25, 25))
    d.rectangle([234, 6, 314, 64], fill=(255, 215, 0))
    return im


class TestApparelMatcherPosesAndCleanliness(unittest.TestCase):
    def test_01_classify_hanging_top(self) -> None:
        feat = am.extract_features(_synth_hanging_top())
        self.assertEqual(feat["pose_label"], "hanging_top")
        self.assertEqual(feat["advice"]["recommended_preset"], "studio_shadow")

    def test_02_classify_hanging_shorts(self) -> None:
        feat = am.extract_features(_synth_hanging_shorts())
        self.assertEqual(feat["pose_label"], "hanging_shorts")
        self.assertEqual(feat["advice"]["recommended_preset"], "studio_shadow")

    def test_03_classify_folded_square(self) -> None:
        feat = am.extract_features(_synth_folded_square())
        self.assertEqual(feat["pose_label"], "folded_square")
        self.assertEqual(feat["advice"]["recommended_preset"], "ecommerce_white")

    def test_04_classify_folded_pants(self) -> None:
        feat = am.extract_features(_synth_folded_pants())
        self.assertEqual(feat["pose_label"], "folded_pants")
        self.assertEqual(feat["advice"]["recommended_preset"], "studio_shadow")

    def test_05_classify_stacked_multi(self) -> None:
        feat = am.extract_features(_synth_stacked_multi())
        self.assertEqual(feat["pose_label"], "stacked_multi")
        self.assertEqual(feat["advice"]["recommended_preset"], "ecommerce_white")

    def test_06_classify_closeup_detail(self) -> None:
        feat = am.extract_features(_synth_closeup_detail())
        self.assertEqual(feat["pose_label"], "closeup_detail")
        self.assertEqual(feat["advice"]["recommended_preset"], "warm_home_3d")

    def test_07_dark_backdrop_segmentation_robust(self) -> None:
        feat = am.extract_features(_synth_hanging_top(color=(215, 210, 200), bg=(36, 40, 48)))
        self.assertEqual(feat["pose_label"], "hanging_top")
        self.assertGreater(feat["metrics"]["fill_ratio"], 0.20)

    def test_08_clean_vs_promo_clutter_score(self) -> None:
        clean_feat = am.extract_features(_synth_folded_square())
        dirty_feat = am.extract_features(_synth_cluttered_promo(_synth_folded_square()))
        self.assertGreaterEqual(clean_feat["clean_score"], 0.70, f"clean={clean_feat}")
        self.assertLess(dirty_feat["clean_score"], 0.45, f"dirty={dirty_feat}")
        self.assertGreater(clean_feat["clean_score"] - dirty_feat["clean_score"], 0.35)

    def test_09_preprocess_tilt_and_edge_clutter_advice(self) -> None:
        # Elongated folded pants tilted by ~12 degrees
        im = _synth_folded_pants().rotate(12, resample=Image.Resampling.BILINEAR, fillcolor=(242, 242, 240))
        d = ImageDraw.Draw(im)
        # Add stray foreground clutter along edges
        d.rectangle([0, 0, 320, 14], fill=(60, 60, 60))
        d.rectangle([0, 306, 320, 320], fill=(60, 60, 60))
        feat = am.extract_features(im)
        self.assertNotEqual(feat["advice"]["suggested_rotate_deg"], 0.0)
        self.assertGreater(feat["advice"]["suggested_crop_margin_pct"], 0.0)
        self.assertGreaterEqual(len(feat["advice"]["preprocess_notes"]), 2)

    def test_10_vectors_l2_normalized_and_rgba_safe(self) -> None:
        rgba = _synth_hanging_top().convert("RGBA")
        feat = am.extract_features(rgba)
        self.assertEqual(len(feat["shape_vec"]), 48)
        self.assertEqual(len(feat["color_vec"]), 12)
        sv = np.array(feat["shape_vec"])
        cv = np.array(feat["color_vec"])
        self.assertAlmostEqual(float(np.linalg.norm(sv)), 1.0, places=3)
        self.assertAlmostEqual(float(np.linalg.norm(cv)), 1.0, places=3)
        self.assertRegex(feat["dominant_hex"], r"^#[0-9A-F]{6}$")


class TestApparelMatcherPipelineAndSafety(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.ref_dir = self.tmp / "ref_library"
        self.raw_dir = self.tmp / "raw_camera"
        self.out_dir = self.tmp / "match_out"
        self.db_path = self.tmp / "state" / "refs.db"
        self.ref_dir.mkdir(parents=True)
        self.raw_dir.mkdir(parents=True)

        # Build stratified reference set including internal _备份 folder
        (self.ref_dir / "brand_a").mkdir()
        (self.ref_dir / "brand_b").mkdir()
        (self.ref_dir / "_备份").mkdir()
        _synth_hanging_top((68, 96, 130)).save(self.ref_dir / "brand_a" / "top_clean.jpg", quality=92)
        _synth_cluttered_promo(_synth_hanging_top((68, 96, 130))).save(self.ref_dir / "brand_a" / "top_clutter.jpg", quality=92)
        _synth_hanging_shorts((86, 104, 118)).save(self.ref_dir / "brand_a" / "shorts_clean.jpg", quality=92)
        _synth_folded_square((102, 128, 112)).save(self.ref_dir / "brand_b" / "folded_clean.jpg", quality=92)
        _synth_folded_pants((54, 64, 80)).save(self.ref_dir / "brand_b" / "pants_clean.jpg", quality=92)
        _synth_stacked_multi().save(self.ref_dir / "brand_b" / "stacked_clean.jpg", quality=92)
        _synth_closeup_detail().save(self.ref_dir / "brand_b" / "detail_clean.jpg", quality=92)
        _synth_folded_square((90, 90, 90)).save(self.ref_dir / "_备份" / "ignored_backup.jpg", quality=92)
        # macOS AppleDouble file must be skipped
        (self.ref_dir / "brand_a" / "._ghost.jpg").write_bytes(b"appledouble")

        # Raw camera images + companion .cr2
        _synth_hanging_top((74, 100, 136)).save(self.raw_dir / "IMG_001.JPG", quality=92)
        (self.raw_dir / "img_001.cr2").write_bytes(b"CR2STUB")
        _synth_hanging_shorts((82, 100, 114)).save(self.raw_dir / "IMG_002.JPG", quality=92)
        _synth_folded_square((98, 124, 108)).save(self.raw_dir / "IMG_003.png")
        (self.raw_dir / "._ignored.JPG").write_bytes(b"appledouble")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_11_index_refs_wal_and_skips_internal_and_appledouble(self) -> None:
        res = am.index_references(self.ref_dir, self.db_path, max_files=100, hydrated_only=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["indexed"], 7)
        self.assertEqual(res["skipped_internal"], 1)
        self.assertEqual(res["skipped_dot_underscore"], 1)
        self.assertEqual(res["total_in_db"], 7)

        conn = sqlite3.connect(str(self.db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
        finally:
            conn.close()

    def test_12_index_refs_incremental_idempotent_and_mtime_update(self) -> None:
        r1 = am.index_references(self.ref_dir, self.db_path, max_files=100)
        self.assertEqual(r1["indexed"], 7)
        r2 = am.index_references(self.ref_dir, self.db_path, max_files=100)
        self.assertEqual(r2["indexed"], 0)
        self.assertEqual(r2["skipped_cached"], 7)

        # Modify one file slightly -> only that file re-indexes
        target = self.ref_dir / "brand_b" / "folded_clean.jpg"
        _synth_folded_square((140, 110, 96)).save(target, quality=94)
        st = os.stat(target)
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        r3 = am.index_references(self.ref_dir, self.db_path, max_files=100)
        self.assertEqual(r3["indexed"], 1)
        self.assertEqual(r3["skipped_cached"], 6)

    def test_13_stratified_max_files_deterministic(self) -> None:
        picked1, _ = am.discover_images([self.ref_dir], max_files=4, skip_internal_dirs=True, stratify=True)
        picked2, _ = am.discover_images([self.ref_dir], max_files=4, skip_internal_dirs=True, stratify=True)
        self.assertEqual(picked1, picked2)
        buckets = {p.parent.name for p in picked1}
        self.assertEqual(buckets, {"brand_a", "brand_b"})

    def test_14_match_same_pose_priority_clean_filter_and_cr2_pairing(self) -> None:
        am.index_references(self.ref_dir, self.db_path, max_files=100)
        res = am.match_raw_images([self.raw_dir], self.db_path, self.out_dir, limit=10, top_k=3, min_clean_score=0.5)
        self.assertTrue(res["ok"])
        self.assertEqual(res["matched_count"], 3)
        self.assertEqual(res["skipped_dot_underscore"], 1)

        plan = json.loads((self.out_dir / "match_plan.json").read_text(encoding="utf-8"))
        by_name = {it["filename"]: it for it in plan["items"]}

        top_it = by_name["IMG_001.JPG"]
        self.assertEqual(top_it["pose_label"], "hanging_top")
        self.assertEqual(top_it["cr2_filename"], "img_001.cr2")
        self.assertEqual(top_it["matches"][0]["filename"], "top_clean.jpg")
        self.assertTrue(top_it["matches"][0]["same_pose"])
        # Cluttered top should be ranked behind clean refs when min_clean_score=0.5
        self.assertNotEqual(top_it["matches"][0]["filename"], "top_clutter.jpg")

        shorts_it = by_name["IMG_002.JPG"]
        self.assertEqual(shorts_it["pose_label"], "hanging_shorts")
        self.assertEqual(shorts_it["matches"][0]["filename"], "shorts_clean.jpg")
        self.assertTrue(shorts_it["matches"][0]["same_pose"])

    def test_15_source_dirs_strictly_readonly(self) -> None:
        before_hashes = {
            str(p): _sha256(p)
            for p in list(self.ref_dir.rglob("*.jpg")) + list(self.raw_dir.rglob("*"))
            if p.is_file()
        }
        am.index_references(self.ref_dir, self.db_path, max_files=100)
        am.match_raw_images([self.raw_dir], self.db_path, self.out_dir, limit=10, top_k=3)
        after_hashes = {
            str(p): _sha256(p)
            for p in list(self.ref_dir.rglob("*.jpg")) + list(self.raw_dir.rglob("*"))
            if p.is_file()
        }
        self.assertEqual(before_hashes, after_hashes)

    def test_16_html_gallery_security_hygiene_and_xss_escape(self) -> None:
        am.index_references(self.ref_dir, self.db_path, max_files=100)
        am.match_raw_images([self.raw_dir], self.db_path, self.out_dir, limit=10, top_k=3)
        plan = json.loads((self.out_dir / "match_plan.json").read_text(encoding="utf-8"))
        plan["items"][0]["filename"] = 'bad_<script>alert(1)</script>.png'
        plan["items"][0]["advice"]["preprocess_notes"] = ['note <img src=x onerror=alert(1)>']
        html_doc = am.render_match_gallery_html(plan, embed_thumbs=False)
        disk_html = (self.out_dir / "match_gallery.html").read_text(encoding="utf-8")

        for doc in (html_doc, disk_html):
            low = doc.lower()
            self.assertIn("#0f172a", low)
            self.assertNotIn("#000000", low)
            self.assertIsNone(re.search(r"#000(?![0-9a-fA-F])", doc))
            self.assertIsNone(re.search(r"rgba?\(\s*0\s*,\s*0\s*,\s*0", low))
            self.assertNotIn("http://", low)
            self.assertNotIn("https://", low)
            self.assertNotIn("setInterval", doc)
            for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
                self.assertNotIn(bad, doc)
        self.assertNotIn("<script>alert(1)</script>", html_doc)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_doc)
        self.assertNotIn("<img src=x onerror=alert(1)>", html_doc)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_doc)
        self.assertIn("data:image/jpeg;base64,", disk_html)

    def test_17_cloud_placeholder_never_opened_when_hydrated_only(self) -> None:
        cloud_file = self.raw_dir / "CLOUD_ONLY.JPG"
        _synth_folded_square().save(cloud_file)
        real_lstat = os.lstat

        def _fake_lstat(p):
            st = real_lstat(p)
            if Path(p).name == "CLOUD_ONLY.JPG":
                fake = mock.MagicMock(wraps=st)
                fake.st_mode = st.st_mode
                fake.st_size = st.st_size
                fake.st_mtime_ns = st.st_mtime_ns
                fake.st_file_attributes = am.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | 0x20
                fake.st_reparse_tag = 0
                return fake
            return st

        with mock.patch("os.lstat", side_effect=_fake_lstat):
            found, stats = am.discover_images([cloud_file], hydrated_only=True)
            self.assertEqual(found, [])
            self.assertEqual(stats["skipped_offline"], 1)

        # Hydrated CFAPI file tag (0x9000001A) without OFFLINE/RECALL flags MUST be allowed
        hydrated_cf = mock.MagicMock()
        hydrated_cf.st_mode = 0o100644
        hydrated_cf.st_file_attributes = am.FILE_ATTRIBUTE_REPARSE_POINT | 0x20
        hydrated_cf.st_reparse_tag = am.CFAPI_REPARSE_TAG_BASE
        self.assertFalse(am.is_cloud_placeholder(hydrated_cf))
        self.assertFalse(am.is_dangerous_reparse_or_symlink(cloud_file, hydrated_cf))

    def test_18_ntfs_junction_and_reparse_point_blocked(self) -> None:
        outside = self.tmp / "outside"
        outside.mkdir()
        _synth_folded_square().save(outside / "secret.jpg")

        if os.name == "nt":
            junc = self.raw_dir / "junc_dir"
            p = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside)], capture_output=True, text=True)
            if p.returncode == 0 and junc.exists():
                try:
                    found, stats = am.discover_images([self.raw_dir], hydrated_only=True)
                    names = {f.name for f in found}
                    self.assertNotIn("secret.jpg", names)
                    self.assertGreaterEqual(stats["skipped_reparse"], 1)
                    with self.assertRaises(ValueError):
                        am.index_references(self.ref_dir, self.db_path)
                        am.match_raw_images([self.raw_dir], self.db_path, junc)
                finally:
                    os.rmdir(junc)
        else:
            sym = self.raw_dir / "sym_dir"
            os.symlink(outside, sym)
            try:
                found, stats = am.discover_images([self.raw_dir], hydrated_only=True)
                self.assertNotIn("secret.jpg", {f.name for f in found})
                self.assertGreaterEqual(stats["skipped_reparse"], 1)
            finally:
                sym.unlink()

        # Synthetic FILE_ATTRIBUTE_REPARSE_POINT without CFAPI tag must be blocked
        bad_rep = mock.MagicMock()
        bad_rep.st_mode = 0o100644
        bad_rep.st_file_attributes = am.FILE_ATTRIBUTE_REPARSE_POINT
        bad_rep.st_reparse_tag = am.IO_REPARSE_TAG_MOUNT_POINT
        self.assertTrue(am.is_dangerous_reparse_or_symlink(self.raw_dir / "IMG_001.JPG", bad_rep))

    def test_19_refuses_inplace_output_into_raw_dir(self) -> None:
        am.index_references(self.ref_dir, self.db_path, max_files=100)
        with self.assertRaises(ValueError):
            am.match_raw_images([self.raw_dir], self.db_path, self.raw_dir)

    def test_20_report_subcommand_renders_from_plan_json(self) -> None:
        am.index_references(self.ref_dir, self.db_path, max_files=100)
        am.match_raw_images([self.raw_dir], self.db_path, self.out_dir, limit=10, top_k=3)
        re_html = self.tmp / "re_rendered.html"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = am.main(["report", str(self.out_dir / "match_plan.json"), "--out", str(re_html), "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(re_html.is_file())
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 3)
        self.assertIn("服装造型分类", re_html.read_text(encoding="utf-8"))

    def test_21_cli_version_and_error_exit_codes(self) -> None:
        res_v = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "apparel_matcher.py"), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(res_v.returncode, 0)
        self.assertIn(am.__version__, res_v.stdout)

        res_miss = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "apparel_matcher.py"), "match", str(self.raw_dir), "--db", str(self.tmp / "nope.db"), "--out-dir", str(self.out_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(res_miss.returncode, 2)

    def test_22_no_pycache_generated(self) -> None:
        self.assertTrue(sys.dont_write_bytecode)
        self.assertFalse((REPO_ROOT / "__pycache__").exists())
        self.assertFalse((Path(__file__).resolve().parent / "__pycache__").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
