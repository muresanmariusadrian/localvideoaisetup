"""
Cross-platform unit & smoke tests for Local AI Video Studio (Windows & macOS).
Run: python -m unittest discover -s tests -v
"""

import importlib
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import studio_platform


class TestStudioPlatform(unittest.TestCase):
    def test_current_os_flags_consistent(self):
        self.assertNotEqual(studio_platform.IS_WINDOWS, studio_platform.IS_MACOS)
        if sys.platform.startswith("win"):
            self.assertTrue(studio_platform.IS_WINDOWS)
            self.assertEqual(studio_platform.PLATFORM_NAME, "windows")
            self.assertEqual(studio_platform.PREFERRED_HW_ENCODER, "h264_amf")
        elif sys.platform == "darwin":
            self.assertTrue(studio_platform.IS_MACOS)
            self.assertEqual(studio_platform.PLATFORM_NAME, "macos")
            self.assertEqual(studio_platform.PREFERRED_HW_ENCODER, "h264_videotoolbox")

    def test_simulated_macos_defaults(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("VIDEO_STUDIO_MEDIA_ROOT", "VIDEO_STUDIO_EXPORT_DIR", "VIDEO_STUDIO_MODELS_DIR", "VIDEO_STUDIO_EXPORTS_DIR")
        }
        try:
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch("platform.system", return_value="Darwin"), \
                 mock.patch.object(sys, "platform", "darwin"), \
                 mock.patch.object(studio_platform, "_load_studio_config", return_value={}):
                reloaded = importlib.reload(studio_platform)
                self.assertTrue(reloaded.IS_MACOS)
                self.assertFalse(reloaded.IS_WINDOWS)
                self.assertEqual(reloaded.PLATFORM_NAME, "macos")
                self.assertEqual(reloaded.PREFERRED_HW_ENCODER, "h264_videotoolbox")
                self.assertTrue(reloaded.DEFAULT_MEDIA_ROOT.endswith("SonyCamera"))
                self.assertTrue(reloaded.DEFAULT_EXPORT_DIR.endswith("EditateVideo"))
        finally:
            importlib.reload(studio_platform)

    def test_env_var_override(self):
        custom_root = os.path.join(REPO_ROOT, "exports", "_test_media_root")
        try:
            with mock.patch.dict(os.environ, {"VIDEO_STUDIO_MEDIA_ROOT": custom_root}):
                reloaded = importlib.reload(studio_platform)
                self.assertEqual(reloaded.DEFAULT_MEDIA_ROOT, os.path.normpath(custom_root))
                self.assertEqual(
                    reloaded.DEFAULT_EXPORT_DIR,
                    os.path.normpath(os.path.join(custom_root, "EditateVideo")),
                )
        finally:
            importlib.reload(studio_platform)

    def test_ffmpeg_and_fonts_resolve(self):
        ff = studio_platform.resolve_ffmpeg_exe()
        self.assertTrue(os.path.isfile(ff), f"FFmpeg binary missing: {ff}")
        # At least one serif and one sans font must resolve on both Windows and macOS
        sans = studio_platform.get_studio_font_candidates(bold=False, family="sans")
        serif = studio_platform.get_studio_font_candidates(bold=False, family="serif")
        self.assertTrue(any(os.path.exists(p) for p in sans), f"No sans font found: {sans}")
        self.assertTrue(any(os.path.exists(p) for p in serif), f"No serif font found: {serif}")


class TestStudioCoreAndCLI(unittest.TestCase):
    def test_presets_and_romanian_subtitle_render(self):
        import transitions_and_fx as fx
        import video_studio_cli as cli

        presets = cli.load_studio_presets()
        for key in ("alexandra_reel", "sony_cinema_reel", "sony_4k_master"):
            self.assertIn(key, presets)

        plate = fx.build_subtitle_plate(
            540,
            960,
            "Mâncăm sănătos și diversificat.",
            style="clean_minimal",
            font_name="segoe",
            y_pct=55,
        )
        self.assertIsNotNone(plate)
        bgr, alpha = plate
        self.assertEqual(bgr.shape, (960, 540, 3))
        self.assertEqual(alpha.shape, (960, 540))
        self.assertGreater(float(alpha.max()), 0.5)

    def test_cli_doctor_smoke(self):
        cli_path = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        res = subprocess.run(
            [sys.executable, cli_path, "doctor"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(res.stdout)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["ffmpeg_exists"])
        self.assertIn("platform", data)
        self.assertIn("alexandra_reel", data["presets_loaded"])
        self.assertTrue(data["optical_stabilizer_ready"])

    def test_optical_stabilizer_l1_solver_and_config(self):
        import numpy as np
        import optical_stabilizer as stab
        import video_studio_cli as cli

        self.assertIsNone(stab.parse_stabilize_config(None))
        self.assertIsNone(stab.parse_stabilize_config(False))
        cfg = stab.parse_stabilize_config("cinema")
        self.assertEqual(cfg["mode"], "cinema")
        self.assertAlmostEqual(cfg["crop_scale"], 1.10, places=2)

        custom = stab.parse_stabilize_config({"mode": "tripod", "crop_scale": 1.15})
        self.assertEqual(custom["mode"], "tripod")
        self.assertAlmostEqual(custom["crop_scale"], 1.15, places=2)

        # Synthetic shaky pan: linear pan + high-frequency handheld jitter
        t = np.arange(120, dtype=np.float64)
        rng = np.random.default_rng(42)
        raw_path = 0.004 * t + rng.normal(0.0, 0.012, size=len(t))
        max_dev = 0.035
        smooth = stab.solve_l1_optimal_path(raw_path, max_dev=max_dev, w1=0.5, w2=20.0, w3=200.0)

        # Strict crop-margin bound (zero black borders)
        self.assertLessEqual(float(np.max(np.abs(smooth - raw_path))), max_dev + 1e-6)
        # Significant acceleration jitter reduction
        raw_acc = float(np.sqrt(np.mean(np.diff(raw_path, n=2) ** 2)))
        smooth_acc = float(np.sqrt(np.mean(np.diff(smooth, n=2) ** 2)))
        self.assertLess(smooth_acc, raw_acc * 0.25)

        # Cache path must differ when stabilization is enabled
        p1 = cli.compute_norm_cache_path("a.mp4", 1, 0, None, 1.0, 1920, 1080, 25, "smart_crop", None, 1.0, stabilize=None)
        p2 = cli.compute_norm_cache_path("a.mp4", 1, 0, None, 1.0, 1920, 1080, 25, "smart_crop", None, 1.0, stabilize="cinema")
        self.assertNotEqual(p1, p2)

    def _make_synthetic_shaky_mp4(self, out_path, width=640, height=360, fps=50, n_frames=50):
        """Creates a textured 50fps synthetic pan video with handheld X/Y/roll jitter for E2E tests."""
        import cv2
        import numpy as np
        import media_ingest

        rng = np.random.default_rng(123)
        # Large textured canvas (rich corners for optical flow tracking)
        cw, ch = width + 240, height + 160
        canvas = np.full((ch, cw, 3), 120, dtype=np.uint8)
        for _ in range(180):
            x = int(rng.integers(20, cw - 20))
            y = int(rng.integers(20, ch - 20))
            r = int(rng.integers(6, 22))
            col = tuple(int(c) for c in rng.integers(30, 235, size=3))
            cv2.rectangle(canvas, (x - r, y - r), (x + r, y + r), col, -1)
            cv2.circle(canvas, (x, y), max(3, r // 2), (240, 240, 240), 1)

        ff = media_ingest.get_ffmpeg_exe()
        proc = subprocess.Popen(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-an",
                out_path,
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        cx, cy = cw * 0.5, ch * 0.5
        for i in range(n_frames):
            # Smooth horizontal pan + handheld jitter in X, Y, and roll
            pan_x = -40.0 + (80.0 * i / max(n_frames - 1, 1))
            jx = float(4.5 * np.sin(i * 1.1) + rng.normal(0.0, 1.8))
            jy = float(3.0 * np.cos(i * 1.4) + rng.normal(0.0, 1.2))
            ang = float(0.6 * np.sin(i * 0.9))
            M = cv2.getRotationMatrix2D((cx + pan_x + jx, cy + jy), ang, 1.0)
            M[0, 2] -= (cx + pan_x + jx) - width * 0.5
            M[1, 2] -= (cy + jy) - height * 0.5
            frame = cv2.warpAffine(canvas, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        self.assertEqual(ret, 0, "Failed to encode synthetic shaky test MP4")
        return out_path

    def test_optical_stabilizer_end_to_end_and_render_regression(self):
        import tempfile
        import cv2
        import media_ingest
        import optical_stabilizer as stab

        with tempfile.TemporaryDirectory() as tmpdir:
            shaky_mp4 = self._make_synthetic_shaky_mp4(os.path.join(tmpdir, "shaky_50p.mp4"))
            meta = media_ingest.inspect_media(shaky_mp4, detect_focus=False)
            self.assertEqual(meta["width"], 640)
            self.assertEqual(meta["height"], 360)

            # 1. Direct E2E stabilization (same-aspect 16:9)
            stab_16_9 = os.path.join(tmpdir, "stab_16_9.mp4")
            _, stats = stab.stabilize_and_normalize_clip(
                shaky_mp4,
                stab_16_9,
                meta=meta,
                target_w=640,
                target_h=360,
                target_fps=50,
                stabilize_cfg={"mode": "cinema", "crop_scale": 1.10},
            )
            self.assertTrue(os.path.isfile(stab_16_9))
            self.assertGreater(os.path.getsize(stab_16_9), 4096)

            raw_m = stab.compute_shake_metrics(stab.extract_camera_motion(shaky_mp4, 640, 360, proxy_w=320))
            out_m = stab.compute_shake_metrics(stab.extract_camera_motion(stab_16_9, 640, 360, proxy_w=320))
            self.assertLess(out_m["rms_acc_x_1080px"], raw_m["rms_acc_x_1080px"] * 0.45)
            self.assertLess(out_m["rms_acc_y_1080px"], raw_m["rms_acc_y_1080px"] * 0.45)

            # Check zero black border pixels on middle frame
            cap = cv2.VideoCapture(stab_16_9)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 20)
            ok, fr = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertGreater(float(fr[:8, :, :].mean()), 30.0)
            self.assertGreater(float(fr[-8:, :, :].mean()), 30.0)
            self.assertGreater(float(fr[:, :8, :].mean()), 30.0)
            self.assertGreater(float(fr[:, -8:, :].mean()), 30.0)

            # 2. Cross-aspect 16:9 -> 9:16 stabilization smoke test
            stab_9_16 = os.path.join(tmpdir, "stab_9_16.mp4")
            stab.stabilize_and_normalize_clip(
                shaky_mp4,
                stab_9_16,
                meta=meta,
                target_w=270,
                target_h=480,
                target_fps=25,
                stabilize_cfg="cinema",
            )
            m_vert = media_ingest.inspect_media(stab_9_16, detect_focus=False)
            self.assertEqual((m_vert["width"], m_vert["height"]), (270, 480))

            # 3. Full CLI timeline render regression (multi-clip + transition + subtitle + color_adjust + stabilize)
            tl_path = os.path.join(tmpdir, "regression_tl.json")
            out_mp4 = os.path.join(tmpdir, "regression_out.mp4")
            tl = {
                "resolution": "16:9",
                "fps": 25,
                "loudnorm": False,
                "color_adjust": {"contrast": 6, "shadows": 8},
                "subtitles": [{"start_sec": 0.1, "end_sec": 0.9, "text": "Test stabilizare 50fps"}],
                "clips": [
                    {
                        "path": shaky_mp4,
                        "start_sec": 0.0,
                        "duration_sec": 0.6,
                        "stabilize": "cinema",
                        "transition_to_next": {"type": "crossfade", "duration_sec": 0.2},
                    },
                    {
                        "path": shaky_mp4,
                        "start_sec": 0.3,
                        "duration_sec": 0.6,
                        "crop_scale": 1.16,
                        "stabilize": False,
                    },
                ],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f)

            cli_path = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
            res = subprocess.run(
                [sys.executable, cli_path, "render", "--timeline", tl_path, "--output", out_mp4, "--preview"],
                capture_output=True,
                text=True,
                check=True,
            )
            # Extract final JSON object from stdout (ignoring PROGRESS lines)
            json_start = res.stdout.find("{")
            payload = json.loads(res.stdout[json_start:])
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["validation"]["passed"])
            self.assertEqual(payload["validation"]["metrics"]["black_frames_count"], 0)
            self.assertTrue(os.path.isfile(out_mp4))


if __name__ == "__main__":
    unittest.main()
