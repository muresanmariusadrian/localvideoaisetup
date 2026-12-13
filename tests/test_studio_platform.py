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


if __name__ == "__main__":
    unittest.main()
