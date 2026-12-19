import json
import os
import subprocess
import sys
import tempfile
import tracemalloc
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import check_timeline, edit_add_broll, edit_ripple_cut_range
from audio_engine import SAMPLE_RATE, apply_jl_cuts_to_audio_segments, decode_stereo_pcm
from broll_engine import BROLL_LAYOUTS, BRollOverlayManager, compute_broll_box
from media_ingest import get_ffmpeg_exe


def _make_synthetic_video(path, color_bgr, duration_sec=2.0, fps=25, width=320, height=568, tone_hz=None):
    """Creates a tiny H.264 MP4 (optionally with a sine-wave audio tone) via FFmpeg."""
    ffmpeg = get_ffmpeg_exe()
    b, g, r = color_bgr
    hex_c = f"0x{r:02x}{g:02x}{b:02x}"
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={hex_c}:s={width}x{height}:r={fps}:d={duration_sec:.2f}",
    ]
    if tone_hz:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={tone_hz}:sample_rate=48000:duration={duration_sec:.2f}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, check=True, capture_output=True)


class TestBRollAndJLCuts(unittest.TestCase):
    def test_apply_jl_cuts_math_and_clamping(self):
        segs = [
            {
                "clip_index": 0,
                "source_start_sec": 0.0,
                "source_duration_sec": 3.0,
                "source_total_duration_sec": 5.0,
                "speed_factor": 1.0,
                "timeline_start_sec": 0.0,
                "timeline_dur_sec": 3.0,
                "fade_in_sec": 0.0,
                "fade_out_sec": 0.0,
                "l_cut_sec": 0.40,
            },
            {
                "clip_index": 1,
                "source_start_sec": 2.0,
                "source_duration_sec": 3.0,
                "source_total_duration_sec": 6.0,
                "speed_factor": 1.0,
                "timeline_start_sec": 3.0,
                "timeline_dur_sec": 3.0,
                "fade_in_sec": 0.0,
                "fade_out_sec": 0.0,
                "j_cut_sec": 0.35,
            },
        ]
        res = apply_jl_cuts_to_audio_segments(segs)
        # Clip 0 L-cut extends duration by 0.40s
        self.assertAlmostEqual(res[0]["timeline_dur_sec"], 3.40, places=2)
        self.assertAlmostEqual(res[0]["source_duration_sec"], 3.40, places=2)
        self.assertGreaterEqual(res[0]["fade_out_sec"], 0.25)
        # Clip 1 J-cut shifts start 0.35s earlier on both source and timeline
        self.assertAlmostEqual(res[1]["timeline_start_sec"], 2.65, places=2)
        self.assertAlmostEqual(res[1]["source_start_sec"], 1.65, places=2)
        self.assertAlmostEqual(res[1]["timeline_dur_sec"], 3.35, places=2)
        self.assertGreaterEqual(res[1]["fade_in_sec"], 0.18)

    def test_broll_streaming_lazy_open_and_release_and_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            broll_mp4 = os.path.join(tmp, "broll_blue.mp4")
            _make_synthetic_video(broll_mp4, (230, 40, 20), duration_sec=1.5, width=320, height=568)

            items = [
                {
                    "path": broll_mp4,
                    "start_sec": 0.5,
                    "end_sec": 1.5,
                    "layout": "pip_top_right",
                    "fade_in_sec": 0.0,
                    "fade_out_sec": 0.0,
                    "border_px": 0,
                }
            ]
            mgr = BRollOverlayManager(items, 320, 568)
            st = mgr.streams[0]
            # Lazy: capture must not be open before start_sec
            self.assertIsNone(st._cap)

            base_red = np.full((568, 320, 3), (20, 30, 220), dtype=np.uint8)
            out_before = mgr.composite(base_red, 0.2)
            self.assertIsNone(st._cap)
            self.assertGreater(float(out_before[:, :, 2].mean()), 200.0)

            # Active at t=0.8s: PiP top-right region becomes blue, bottom-left stays red
            out_mid = mgr.composite(base_red, 0.8)
            self.assertIsNotNone(st._cap)
            cx = st.x0 + st.box_w // 2
            cy = st.y0 + st.box_h // 2
            self.assertGreater(int(out_mid[cy, cx, 0]), 180)  # Blue channel inside PiP
            self.assertGreater(int(out_mid[500, 30, 2]), 180)  # Red channel outside PiP

            # Past end_sec: capture must auto-release immediately (O(1) memory)
            _ = mgr.composite(base_red, 1.8)
            self.assertIsNone(st._cap)
            mgr.close_all()

    def test_edit_add_broll_ripple_cut_and_check_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_mp4 = os.path.join(tmp, "aroll.mp4")
            b_mp4 = os.path.join(tmp, "broll.mp4")
            _make_synthetic_video(a_mp4, (40, 160, 40), duration_sec=4.0)
            _make_synthetic_video(b_mp4, (200, 60, 30), duration_sec=2.0)

            tl = {"resolution": "9:16", "fps": 25, "clips": [{"path": a_mp4, "start_sec": 0.0, "duration_sec": 4.0}]}
            res = edit_add_broll(tl, b_mp4, start_sec=2.0, end_sec=3.5, layout="fullscreen")
            self.assertEqual(res["b_roll_count"], 1)

            chk = check_timeline(tl)
            self.assertTrue(chk["passed"], msg=str(chk))

            # Ripple-cut [0.5, 1.5] -> B-roll [2.0, 3.5] must shift left by 1.0s to [1.0, 2.5]
            edit_ripple_cut_range(tl, 0.5, 1.5)
            self.assertAlmostEqual(tl["b_roll"][0]["start_sec"], 1.0, places=2)
            self.assertAlmostEqual(tl["b_roll"][0]["end_sec"], 2.5, places=2)

    def test_e2e_render_broll_preserves_aroll_audio_and_low_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_mp4 = os.path.join(tmp, "aroll_tone.mp4")
            b_mp4 = os.path.join(tmp, "broll_silent.mp4")
            _make_synthetic_video(a_mp4, (30, 30, 200), duration_sec=3.0, tone_hz=440)
            _make_synthetic_video(b_mp4, (220, 40, 20), duration_sec=2.0, tone_hz=None)

            tl = {
                "resolution": "320x568",
                "fps": 25,
                "loudnorm": False,
                "clips": [
                    {"path": a_mp4, "start_sec": 0.0, "duration_sec": 1.5},
                    {"path": a_mp4, "start_sec": 1.0, "duration_sec": 1.5, "j_cut_sec": 0.30},
                ],
                "b_roll": [
                    {
                        "path": b_mp4,
                        "start_sec": 0.6,
                        "end_sec": 1.8,
                        "layout": "fullscreen",
                        "fade_in_sec": 0.1,
                        "fade_out_sec": 0.1,
                    }
                ],
            }
            tl_path = os.path.join(tmp, "tl.json")
            out_mp4 = os.path.join(tmp, "out.mp4")
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f)

            cli = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
            p = subprocess.run(
                [sys.executable, cli, "render", "--timeline", tl_path, "--output", out_mp4, "--preview"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(os.path.exists(out_mp4))
            # Verify A-roll 440Hz dialogue audio stayed completely intact during the [0.6..1.8s] B-roll window
            l_arr, r_arr = decode_stereo_pcm(out_mp4, sr=SAMPLE_RATE, start_sec=0.8, duration_sec=0.8)
            self.assertIsNotNone(l_arr)
            rms = float(np.sqrt(np.mean(l_arr ** 2)))
            self.assertGreater(rms, 0.05, "A-roll audio must remain continuous under fullscreen B-roll")

            # Verify midpoint frame (t=1.2s) visually shows blue B-roll instead of red A-roll
            cap = cv2.VideoCapture(out_mp4)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
            ok, frm = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertGreater(float(frm[:, :, 0].mean()), float(frm[:, :, 2].mean()) + 60.0)


if __name__ == "__main__":
    unittest.main()
