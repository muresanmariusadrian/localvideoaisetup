import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import studio_platform
import video_studio_cli


class TestStudioV2Upgrades(unittest.TestCase):
    def test_preset_extends_inheritance(self):
        presets = video_studio_cli.load_studio_presets()
        self.assertIn("alexandra_golden_slate", presets)
        self.assertIn("alexandra_reel", presets)
        self.assertIn("sony_cinema_reel", presets)
        # Inherited question_defaults without duplicating JSON
        self.assertEqual(presets["alexandra_reel"]["question_defaults"]["font"], "georgia")
        self.assertEqual(presets["sony_cinema_reel"]["question_defaults"]["animation"], "typewriter_drop")
        # replace_color_adjust kept alexandra_reel clean while alexandra_golden_slate has film_grain
        self.assertNotIn("shadow_tint", presets["alexandra_reel"]["color_adjust"])
        self.assertGreaterEqual(presets["alexandra_golden_slate"]["color_adjust"].get("film_grain", 0), 4)
        self.assertEqual(presets["sony_cinema_reel"]["subtitle_y_pct"], 62)

    def test_onnx_providers_and_whisper_backend(self):
        provs = studio_platform.get_onnx_providers()
        self.assertIsInstance(provs, list)
        self.assertIn("CPUExecutionProvider", provs)
        wb = studio_platform.get_preferred_whisper_backend()
        self.assertIn(wb, ("faster_whisper_cpu", "mlx_whisper", "lemonade_npu_api"))

    def test_instagram_max_hardened_profile(self):
        prof = video_studio_cli.resolve_export_quality({"export_quality": "instagram_max"})
        self.assertEqual(prof["maxrate"], "15M")
        self.assertEqual(prof["preset"], "slow")
        self.assertIn("aq-mode=3", prof.get("x264_params", ""))

    def test_export_otio_cli(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            tl_path = os.path.join(tmpdir, "sample.json")
            otio_path = os.path.join(tmpdir, "sample.otio")
            tl = {
                "preset": "alexandra_golden_slate",
                "subtitles": [{"start_sec": 0.5, "end_sec": 2.0, "text": "Salut România"}],
                "b_roll": [{"path": "broll.mp4", "start_sec": 1.0, "end_sec": 2.5}],
                "clips": [
                    {"path": "clip1.mp4", "start_sec": 2.0, "duration_sec": 4.0, "crop_scale": 1.16},
                    {"path": "clip2.mp4", "start_sec": 0.0, "duration_sec": 3.0, "speed": 0.5},
                ],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f)
            res = subprocess.run(
                [sys.executable, cli_script, "export-otio", "--timeline", tl_path, "--output", otio_path],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(os.path.exists(otio_path))
            with open(otio_path, "r", encoding="utf-8") as f:
                doc = json.load(f)
            self.assertEqual(doc["OTIO_SCHEMA"], "Timeline.1")
            self.assertEqual(len(doc["tracks"]["children"]), 2)
            self.assertEqual(len(doc["tracks"]["children"][0]["children"]), 2)
            self.assertEqual(len(doc["tracks"]["children"][0]["markers"]), 1)


if __name__ == "__main__":
    unittest.main()
