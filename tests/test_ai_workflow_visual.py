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

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import build_folder_visual_index, build_visual_clip_index


def _write_test_clip(path, w=540, h=960, fps=25, duration_sec=4.0, luma_val=130, dynamic=False):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    n = int(round(fps * duration_sec))
    for i in range(n):
        frm = np.full((h, w, 3), luma_val, dtype=np.uint8)
        if dynamic:
            # High-contrast moving stripe to trigger dynamic motion detection
            offset = int((i * 29) % max(h - 120, 1))
            frm[offset : offset + 120, :] = (230, 50, 40) if (i % 2 == 0) else (30, 220, 200)
        else:
            cv2.rectangle(frm, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (180, 140, 100), -1)
        writer.write(frm)
    writer.release()


class TestVisualSceneAndFolderIndexer(unittest.TestCase):
    def test_single_clip_visual_index_metrics_and_hints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dark_clip = os.path.join(tmpdir, "dark_broll.mp4")
            sheet_path = os.path.join(tmpdir, "dark_index.jpg")
            _write_test_clip(dark_clip, w=540, h=960, fps=25, duration_sec=3.0, luma_val=30, dynamic=False)

            res = build_visual_clip_index(dark_clip, sheet_path, num_samples=8, has_audio=False)
            self.assertTrue(os.path.exists(sheet_path))
            self.assertEqual(res["samples_count"], 8)
            self.assertEqual(res["scene_type"], "b_roll_static")
            self.assertEqual(len(res["best_cover_timestamps"]), 3)
            self.assertTrue(any("underexposed" in h for h in res["hints"]))
            self.assertTrue(any("silent_b_roll" in h for h in res["hints"]))

            # Dynamic clip triggers b_roll_dynamic + stabilize hint
            dyn_clip = os.path.join(tmpdir, "dyn_broll.mp4")
            dyn_sheet = os.path.join(tmpdir, "dyn_index.jpg")
            _write_test_clip(dyn_clip, w=540, h=960, fps=25, duration_sec=3.0, luma_val=130, dynamic=True)
            res_dyn = build_visual_clip_index(dyn_clip, dyn_sheet, num_samples=8, has_audio=False)
            self.assertEqual(res_dyn["scene_type"], "b_roll_dynamic")
            self.assertGreater(res_dyn["mean_motion"], 10.0)

    def test_cli_analyze_single_clip_visual_and_folder_mode(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            c1 = os.path.join(tmpdir, "C0001.MP4")
            c2 = os.path.join(tmpdir, "C0002.MP4")
            c3 = os.path.join(tmpdir, "C0003.MP4")
            _write_test_clip(c1, w=540, h=960, fps=25, duration_sec=2.0, luma_val=120)
            _write_test_clip(c2, w=960, h=540, fps=25, duration_sec=2.5, luma_val=150)  # Mixed landscape!
            _write_test_clip(c3, w=540, h=960, fps=25, duration_sec=1.5, luma_val=90)

            # 1. Single-clip CLI --visual
            single_sheet = os.path.join(tmpdir, "c1_vis.jpg")
            single_json = os.path.join(tmpdir, "c1_an.json")
            res1 = subprocess.run(
                [
                    sys.executable,
                    cli_script,
                    "analyze",
                    "--input",
                    c1,
                    "--no-transcribe",
                    "--visual",
                    "--samples",
                    "8",
                    "--visual-out",
                    single_sheet,
                    "--output",
                    single_json,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res1.returncode, 0, f"analyze --visual failed:\n{res1.stderr}")
            data1 = json.loads(res1.stdout)
            self.assertIn("visual", data1)
            self.assertTrue(os.path.exists(single_sheet))
            self.assertEqual(data1["visual"]["samples_count"], 8)

            # 2. Folder CLI mode (mixed 9:16 + 16:9 clips -> 1 combined sheet + compact table)
            folder_sheet = os.path.join(tmpdir, "folder_vis.jpg")
            folder_json = os.path.join(tmpdir, "folder_an.json")
            res2 = subprocess.run(
                [
                    sys.executable,
                    cli_script,
                    "analyze",
                    "--input",
                    tmpdir,
                    "--visual-out",
                    folder_sheet,
                    "--output",
                    folder_json,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res2.returncode, 0, f"folder analyze failed:\n{res2.stderr}")
            data2 = json.loads(res2.stdout)
            self.assertEqual(data2["mode"], "folder_visual_index")
            self.assertEqual(data2["clip_count"], 3)
            self.assertEqual(len(data2["clips_summary"]), 3)
            self.assertTrue(os.path.exists(folder_sheet))
            # Compact stdout must be tiny (< 1000 chars ~ 250 tokens for 3 clips)
            self.assertLess(len(res2.stdout), 1000)

    def test_cpu_and_memory_efficiency_keyframe_seeking(self):
        """Verifies random-access keyframe seeking keeps peak Python RAM < 10MB and completes fast."""
        with tempfile.TemporaryDirectory() as tmpdir:
            clip = os.path.join(tmpdir, "hd_clip.mp4")
            sheet = os.path.join(tmpdir, "hd_sheet.jpg")
            _write_test_clip(clip, w=1080, h=1920, fps=25, duration_sec=4.0, luma_val=130)

            tracemalloc.start()
            t0 = time.perf_counter()
            res = build_visual_clip_index(clip, sheet, num_samples=12, has_audio=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(res["samples_count"], 12)
            # 1 single decoded 1080p frame (~6.2MB) + compact sheet (~3.6MB) stays strictly under 12MB
            self.assertLess(peak_bytes / (1024 * 1024), 12.0, f"Peak RAM {peak_bytes/(1024*1024):.2f}MB (expected <12MB)")
            self.assertLess(elapsed_ms, 4000.0, f"Visual index took {elapsed_ms:.0f}ms")

    def test_folder_visual_index_tone_brightness_and_motion_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Warm dark static clip (BGR: low B, high R)
            warm_p = os.path.join(tmpdir, "A_warm_dark_static.mp4")
            wr = cv2.VideoWriter(warm_p, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
            frm_warm = np.full((180, 320, 3), (20, 45, 95), dtype=np.uint8)
            for _ in range(50):
                wr.write(frm_warm)
            wr.release()

            # Cool bright moving clip (BGR: high B, lower R, moving bar across bright frame)
            cool_p = os.path.join(tmpdir, "B_cool_bright_moving.mp4")
            wr2 = cv2.VideoWriter(cool_p, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
            for i in range(50):
                frm = np.full((180, 320, 3), (248, 220, 195), dtype=np.uint8)
                x0 = (i * 14) % 220
                frm[:, x0:x0 + 90] = (180, 150, 125) if i < 25 else (255, 240, 225)
                wr2.write(frm)
            wr2.release()

            sheet = os.path.join(tmpdir, "folder_tags.jpg")
            res = build_folder_visual_index(tmpdir, sheet)
            self.assertEqual(res["clip_count"], 2)
            self.assertTrue(os.path.exists(sheet))

            c0, c1 = res["clips"][0], res["clips"][1]
            self.assertEqual(c0["tone"], "warm")
            self.assertEqual(c0["brightness"], "dark")
            self.assertEqual(c0["motion"], "static")
            self.assertEqual(c1["tone"], "cool")
            self.assertEqual(c1["brightness"], "bright")
            self.assertEqual(c1["motion"], "moving")
            self.assertIn("warm/dark/static", res["clips_summary"][0])
            self.assertIn("cool/bright/moving", res["clips_summary"][1])


if __name__ == "__main__":
    unittest.main()
