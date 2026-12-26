import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np

SCRIPTS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import audio_engine
import ffmpeg_fast_path
import media_ingest
import studio_platform
import video_studio_cli


def _make_sample_clip(path, dur_sec=2.0, with_audio=True):
    ff = media_ingest.get_ffmpeg_exe()
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=25:duration={dur_sec}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_sec}"]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if with_audio:
        cmd += ["-c:a", "aac", "-ac", "2", "-ar", "48000"]
    cmd.append(path)
    subprocess.run(cmd, check=True, capture_output=True)


class TestStudioV2Upgrades(unittest.TestCase):
    def test_preset_extends_inheritance(self):
        presets = video_studio_cli.load_studio_presets()
        self.assertIn("alexandra_golden_slate", presets)
        self.assertIn("alexandra_reel", presets)
        self.assertIn("sony_cinema_reel", presets)
        self.assertEqual(presets["alexandra_reel"]["question_defaults"]["font"], "georgia")
        self.assertEqual(presets["sony_cinema_reel"]["question_defaults"]["animation"], "typewriter_drop")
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
                "b_roll": [
                    {"path": "broll1.mp4", "start_sec": 1.0, "end_sec": 2.5},
                    {"path": "broll2.mp4", "start_sec": 1.5, "end_sec": 3.0, "speed": 1.5},
                ],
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
            # 1 main track + 2 non-overlapping B-roll tracks (since broll1 & broll2 overlap)
            self.assertEqual(len(doc["tracks"]["children"]), 3)
            self.assertEqual(len(doc["tracks"]["children"][0]["children"]), 2)
            self.assertEqual(len(doc["tracks"]["children"][0]["markers"]), 1)

    def test_ffmpeg_10bit_fast_path_eligibility_and_e2e_render(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            clip = os.path.join(tmpdir, "src.mp4")
            _make_sample_clip(clip, dur_sec=2.5, with_audio=True)
            tl_clean = {
                "resolution": "9:16_preview",
                "fps": 25,
                "export_quality": "instagram_max",
                "color_adjust": {"brightness": 5, "contrast": 8, "saturation": 4, "vignette": 12},
                "fade_in_sec": 0.2,
                "fade_out_sec": 0.2,
                "loudnorm": True,
                "clips": [
                    {"path": clip, "start_sec": 0.0, "duration_sec": 1.0, "crop_scale": 1.0},
                    {"path": clip, "start_sec": 1.0, "duration_sec": 1.0, "crop_scale": 1.18},
                ],
            }
            ok, reason = ffmpeg_fast_path.can_use_ffmpeg_fast_path(tl_clean)
            self.assertTrue(ok, reason)

            tl_subs = dict(tl_clean, subtitles=[{"start_sec": 0.2, "end_sec": 1.0, "text": "Salut"}])
            ok_s, reason_s = ffmpeg_fast_path.can_use_ffmpeg_fast_path(tl_subs)
            self.assertFalse(ok_s)
            self.assertEqual(reason_s, "has_subtitles")

            tl_path = os.path.join(tmpdir, "fast.json")
            out_mp4 = os.path.join(tmpdir, "fast_out.mp4")
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl_clean, f)
            res = subprocess.run(
                [sys.executable, cli_script, "render", "--timeline", tl_path, "--output", out_mp4, "--quality-profile", "instagram_max"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(res.returncode, 0, f"Fast path render failed:\n{res.stderr}\n{res.stdout}")
            data = json.loads(res.stdout[res.stdout.find("{"):])
            self.assertEqual(data["render_engine"], "ffmpeg_10bit_fast_path")
            self.assertTrue(data["validation"]["passed"])
            self.assertFalse(data["validation"]["metrics"]["audio_clipped"])
            self.assertAlmostEqual(data["validation"]["metrics"]["integrated_lufs"], -14.0, delta=1.5)

    def test_studio_reel_one_command_and_brand_cover(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            clip = os.path.join(tmpdir, "raw_reel.mp4")
            _make_sample_clip(clip, dur_sec=2.0, with_audio=True)
            tl_path = os.path.join(tmpdir, "reel_tl.json")
            out_mp4 = os.path.join(tmpdir, "reel_final.mp4")

            # 1. Stop at storyboard
            r_sb = subprocess.run(
                [
                    sys.executable, cli_script, "reel",
                    "--input", clip, "--timeline", tl_path,
                    "--no-transcribe", "--stop-at", "storyboard",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r_sb.returncode, 0, r_sb.stderr)
            sb_data = json.loads(r_sb.stdout[r_sb.stdout.find("{"):])
            self.assertEqual(sb_data["stopped_at"], "storyboard")
            self.assertTrue(os.path.exists(sb_data["storyboard_path"]))

            # 2. Full 1-command render + unified Alexandra brand cover
            r_full = subprocess.run(
                [
                    sys.executable, cli_script, "reel",
                    "--input", clip, "--timeline", tl_path, "--output", out_mp4,
                    "--no-transcribe", "--preview", "--cover",
                    "--cover-top-text", "Sub Lupa",
                    "--cover-bottom-lines", "Test Cover", "Natural Cinema",
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(r_full.returncode, 0, f"{r_full.stderr}\n{r_full.stdout}")
            self.assertTrue(os.path.exists(out_mp4))
            cover_jpg = os.path.splitext(out_mp4)[0] + "_cover.jpg"
            self.assertTrue(os.path.exists(cover_jpg))

    def test_audio_mutes_subtle_room_tone_floor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clip = os.path.join(tmpdir, "tone.mp4")
            _make_sample_clip(clip, dur_sec=2.0, with_audio=True)
            wav_out = os.path.join(tmpdir, "mix.wav")
            segs = [{
                "clip_index": 0, "source_path": clip,
                "source_start_sec": 0.0, "source_duration_sec": 2.0,
                "speed_factor": 1.0, "timeline_start_sec": 0.0, "timeline_dur_sec": 2.0,
                "fade_in_sec": 0.0, "fade_out_sec": 0.0, "volume": 1.0, "mute": False,
            }]
            ok = audio_engine.build_timeline_master_audio(
                total_duration_sec=2.0,
                clip_audio_segments=segs,
                transition_log=[],
                audio_cfg=None,
                output_wav_path=wav_out,
                enable_sfx=False,
                audio_mutes=[{"start_sec": 0.5, "end_sec": 1.5, "fade_sec": 0.05}],
            )
            self.assertTrue(ok)
            import wave
            with wave.open(wav_out, "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            stereo = pcm.reshape(-1, 2)
            mid = stereo[int(0.7 * 48000):int(1.3 * 48000), 0]
            rms = float(np.sqrt(np.mean(mid ** 2)))
            # Subtle warm room-tone floor (~ -54 dB = 0.002), well below speech yet non-zero
            self.assertGreater(rms, 0.0005)
            self.assertLess(rms, 0.01)


if __name__ == "__main__":
    unittest.main()
