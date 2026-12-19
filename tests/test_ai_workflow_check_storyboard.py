import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import check_timeline, render_timeline_storyboard
from video_studio_cli import resolve_resolution, resolve_timeline_presets_and_questions


def _write_clip(path, w=540, h=960, fps=25, duration_sec=3.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(path, fourcc, fps, (w, h))
    n = int(round(fps * duration_sec))
    for i in range(n):
        frm = np.full((h, w, 3), (45, 130, 210), dtype=np.uint8)
        cv2.circle(frm, (w // 2, int(h * 0.42)), 70, (60, 220, 100), -1)
        wr.write(frm)
    wr.release()


def _write_photo(path, w=400, h=300):
    im = Image.new("RGB", (w, h), (210, 65, 55))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, w - 40, h - 40], fill=(45, 195, 120))
    im.save(path)


class TestCheckAndStoryboard(unittest.TestCase):
    def test_check_catches_typos_missing_files_and_bad_bounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "clip.mp4")
            _write_clip(vid, duration_sec=3.0)

            bad_tl = {
                "preset": "alexandra_reel",
                "fade_in": 0.5,  # Typo! Should suggest fade_in_sec
                "pictures": [
                    {"path": os.path.join(tmpdir, "missing.jpg"), "start_sec": 2.0, "end_sec": 1.0, "layout": "polroid"}
                ],
                "clips": [
                    {
                        "path": vid,
                        "start_sec": 0.0,
                        "duration_sec": 5.0,  # Exceeds 3.0s source
                        "transition_to_next": {"type": "bw_fad", "duration_sec": 0.5},  # Typo -> bw_fade
                    },
                    {"path": vid, "start_sec": 0.0, "duration_sec": 2.0},
                ],
            }
            rep = check_timeline(bad_tl, resolve_fn=resolve_timeline_presets_and_questions)
            self.assertFalse(rep["passed"])
            self.assertTrue(any("fade_in_sec" in w for w in rep["warnings"]), rep["warnings"])
            self.assertTrue(any("polaroid" in w for w in rep["warnings"]), rep["warnings"])
            self.assertTrue(any("exceeds source duration" in w for w in rep["warnings"]), rep["warnings"])
            self.assertTrue(any("bw_fade" in e for e in rep["errors"]), rep["errors"])
            self.assertTrue(any("pictures[0].path not found" in e for e in rep["errors"]), rep["errors"])

    def test_cli_check_and_storyboard_wysiwyg_and_efficiency(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "clip.mp4")
            pic = os.path.join(tmpdir, "pic.jpg")
            _write_clip(vid, w=540, h=960, fps=25, duration_sec=3.0)
            _write_photo(pic, w=400, h=300)

            tl_path = os.path.join(tmpdir, "good_tl.json")
            sb_jpg = os.path.join(tmpdir, "sb.jpg")
            tl = {
                "preset": "alexandra_reel",
                "bw_fade_in_sec": 0.6,
                "color_fades": [{"start_sec": 1.5, "end_sec": 2.5, "mode": "to_bw_and_back"}],
                "pictures": [
                    {"path": pic, "start_sec": 0.5, "end_sec": 2.5, "layout": "polaroid", "caption": "Cluj 2026"}
                ],
                "subtitles": [{"start_sec": 0.4, "end_sec": 3.8, "text": "Previzualizare rapidă"}],
                "clips": [
                    {
                        "path": vid,
                        "start_sec": 0.0,
                        "duration_sec": 2.5,
                        "crop_scale": 1.16,
                        "transition_to_next": {"type": "bw_fade", "duration_sec": 0.5},
                    },
                    {"path": pic, "duration_sec": 2.0, "fit_mode": "blur_pad"},
                ],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f, indent=2)

            # 1. CLI check
            r_ck = subprocess.run(
                [sys.executable, cli_script, "check", "--timeline", tl_path, "--strict"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_ck.returncode, 0, f"check failed:\n{r_ck.stdout}\n{r_ck.stderr}")
            ck_data = json.loads(r_ck.stdout)
            self.assertTrue(ck_data["passed"])
            self.assertEqual(ck_data["clip_count"], 2)
            self.assertEqual(len(ck_data["storyboard"]), 2)

            # 2. Direct storyboard memory & speed check
            tracemalloc.start()
            t0 = time.perf_counter()
            sb_res = render_timeline_storyboard(
                tl,
                sb_jpg,
                num_frames=8,
                resolve_fn=resolve_timeline_presets_and_questions,
                resolve_res_fn=resolve_resolution,
            )
            sb_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertTrue(os.path.exists(sb_jpg))
            self.assertEqual(sb_res["frames_rendered"], 8)
            self.assertLess(sb_ms, 5000.0)
            self.assertLess(peak_b / (1024 * 1024), 30.0)

            # 3. CLI storyboard smoke
            sb_cli_jpg = os.path.join(tmpdir, "sb_cli.jpg")
            r_sb = subprocess.run(
                [sys.executable, cli_script, "storyboard", "--timeline", tl_path, "--frames", "8", "--output", sb_cli_jpg],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_sb.returncode, 0, f"storyboard CLI failed:\n{r_sb.stderr}")
            self.assertTrue(os.path.exists(sb_cli_jpg))

    def test_check_strict_fails_on_warnings(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "clip.mp4")
            _write_clip(vid, w=540, h=960, fps=25, duration_sec=2.0)
            tl_warn = {
                "preset": "alexandra_reel",
                "output": "should_be_cli_flag.mp4",
                "clips": [{"path": vid, "start_sec": 0.0, "duration_sec": 2.0}],
            }
            rep_relaxed = check_timeline(tl_warn, resolve_fn=resolve_timeline_presets_and_questions, strict=False)
            self.assertTrue(rep_relaxed["passed"])
            self.assertEqual(len(rep_relaxed["warnings"]), 1)

            rep_strict = check_timeline(tl_warn, resolve_fn=resolve_timeline_presets_and_questions, strict=True)
            self.assertFalse(rep_strict["passed"])
            self.assertTrue(rep_strict["strict"])

            tl_path = os.path.join(tmpdir, "warn_tl.json")
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl_warn, f)
            r = subprocess.run(
                [sys.executable, cli_script, "check", "--timeline", tl_path, "--strict"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 2, f"Expected exit 2 under --strict on warnings, got {r.returncode}")
            self.assertFalse(json.loads(r.stdout)["passed"])

    def test_storyboard_samples_short_broll_and_zoom_windows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "main.mp4")
            broll = os.path.join(tmpdir, "broll.mp4")
            _write_clip(vid, w=640, h=360, fps=25, duration_sec=10.0)
            _write_clip(broll, w=640, h=360, fps=25, duration_sec=2.0)

            sb_jpg = os.path.join(tmpdir, "sb_overlay.jpg")
            tl = {
                "resolution": "9:16",
                "fps": 25,
                "auto_reframe": "track_face",
                "b_roll": [{"path": broll, "start_sec": 3.1, "end_sec": 3.9, "layout": "fullscreen"}],
                "zoom_moments": [{"start_sec": 6.2, "end_sec": 6.9, "scale": 1.4, "mode": "smooth"}],
                "clips": [{"path": vid, "start_sec": 0.0, "duration_sec": 10.0}],
            }
            sb_res = render_timeline_storyboard(
                tl,
                sb_jpg,
                num_frames=8,
                resolve_fn=resolve_timeline_presets_and_questions,
                resolve_res_fn=resolve_resolution,
            )
            self.assertTrue(os.path.exists(sb_jpg))
            self.assertEqual(sb_res["frames_rendered"], 8)
            ts = sb_res["sampled_times_sec"]
            self.assertTrue(any(3.1 <= t <= 3.9 for t in ts), f"B-roll window missed: {ts}")
            self.assertTrue(any(6.2 <= t <= 6.9 for t in ts), f"Zoom window missed: {ts}")


if __name__ == "__main__":
    unittest.main()
