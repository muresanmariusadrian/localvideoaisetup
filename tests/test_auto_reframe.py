import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from auto_reframe import (
    AUTO_REFRAME_MODES,
    _create_yunet_detector,
    compute_smooth_reframe_trajectory,
    crop_frame_to_reframe,
    ensure_yunet_model,
    parse_auto_reframe_config,
    reframe_and_normalize_clip,
    reframe_cache_tag,
    smooth_trajectory_1d,
)
from media_ingest import get_ffmpeg_exe


class TestDynamicAutoReframe(unittest.TestCase):
    def test_config_parsing_and_yunet_model(self):
        self.assertIsNone(parse_auto_reframe_config(False))
        self.assertIsNone(parse_auto_reframe_config("none"))
        cfg = parse_auto_reframe_config("track_face")
        self.assertEqual(cfg["mode"], "track_face")
        self.assertEqual(reframe_cache_tag(cfg), "rf_track_face_s4")
        self.assertIsNotNone(ensure_yunet_model(allow_download=False))

    def test_l1_trajectory_smoothing_removes_jitter_while_tracking_pan(self):
        rng = np.random.default_rng(42)
        true_pan = np.linspace(0.25, 0.78, 120)
        noisy = np.clip(true_pan + rng.normal(0.0, 0.025, size=120), 0.1, 0.9)

        smoothed = smooth_trajectory_1d(noisy, AUTO_REFRAME_MODES["track_face"])
        self.assertEqual(smoothed.shape, (120,))

        # Acceleration / jerk energy must drop drastically
        raw_acc = float(np.mean(np.abs(np.diff(noisy, n=2))))
        sm_acc = float(np.mean(np.abs(np.diff(smoothed, n=2))))
        self.assertLess(sm_acc, raw_acc * 0.25, f"Expected >4x smoother path: raw={raw_acc:.4f}, smooth={sm_acc:.4f}")

        # Must still follow the pan from left to right accurately
        mean_err = float(np.mean(np.abs(smoothed - true_pan)))
        self.assertLess(mean_err, 0.04)

    def test_crop_frame_to_reframe_centers_offcenter_subject_zero_black_borders(self):
        # 16:9 frame (640x360) with a bright green marker at x=0.78, y=0.45
        src = np.full((360, 640, 3), (30, 30, 30), dtype=np.uint8)
        mx, my = int(0.78 * 640), int(0.45 * 360)
        cv2.circle(src, (mx, my), 18, (40, 240, 40), -1)

        static_916 = crop_frame_to_reframe(src, 202, 360, (0.50, 0.45))
        tracked_916 = crop_frame_to_reframe(src, 202, 360, (0.78, 0.45))

        self.assertEqual(tracked_916.shape, (360, 202, 3))
        # Static center crop completely misses the green subject at x=0.78
        self.assertLess(float(static_916[:, :, 1].max()), 60.0)
        # Tracked crop puts the green subject right near horizontal center!
        self.assertGreater(float(tracked_916[my, 101, 1]), 200.0)
        # Zero black borders
        self.assertGreater(float(tracked_916[:, 0].mean()), 20.0)
        self.assertGreater(float(tracked_916[:, -1].mean()), 20.0)

    def test_reframe_and_normalize_clip_compare_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_mp4 = os.path.join(tmp, "wide.mp4")
            out_mp4 = os.path.join(tmp, "compare.mp4")
            ffmpeg = get_ffmpeg_exe()
            subprocess.run([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=1.2:size=640x360:rate=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", in_mp4,
            ], check=True, capture_output=True)

            res = reframe_and_normalize_clip(
                in_mp4,
                out_mp4,
                target_w=180,
                target_h=320,
                target_fps=25,
                reframe_cfg="track_face",
                compare_side_by_side=True,
            )
            self.assertEqual(res["status"], "ok")
            self.assertTrue(os.path.exists(out_mp4))
            cap = cv2.VideoCapture(out_mp4)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            self.assertEqual((w, h), (360, 320))

    def test_trajectory_disk_cache_hit_and_singleton_yunet(self):
        d1 = _create_yunet_detector(320, 180, allow_download=False)
        d2 = _create_yunet_detector(320, 180, allow_download=False)
        if d1 is not None:
            self.assertIs(d1, d2)

        with tempfile.TemporaryDirectory() as tmp:
            in_mp4 = os.path.join(tmp, "cache_test.mp4")
            ffmpeg = get_ffmpeg_exe()
            subprocess.run([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=1.0:size=640x360:rate=50",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", in_mp4,
            ], check=True, capture_output=True)

            traj1, stats1 = compute_smooth_reframe_trajectory(
                in_mp4, start_sec=0.0, duration_sec=0.8, target_fps=25, cfg=AUTO_REFRAME_MODES["track_face"], use_cache=True
            )
            self.assertFalse(stats1.get("cache_hit", False))
            traj2, stats2 = compute_smooth_reframe_trajectory(
                in_mp4, start_sec=0.0, duration_sec=0.8, target_fps=25, cfg=AUTO_REFRAME_MODES["track_face"], use_cache=True
            )
            self.assertTrue(stats2.get("cache_hit", False))
            self.assertEqual(traj1.shape, traj2.shape)
            np.testing.assert_allclose(traj1, traj2, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
