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
from PIL import Image

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import (
    edit_add_bw_fade,
    edit_add_picture,
    edit_add_question,
    edit_audio_settings,
    edit_batch,
    edit_color_adjust,
    edit_ripple_cut_range,
)


def _write_clip(path, w=360, h=640, fps=25, duration_sec=6.0):
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frm = np.full((h, w, 3), (70, 130, 190), dtype=np.uint8)
    for _ in range(int(round(fps * duration_sec))):
        wr.write(frm)
    wr.release()


class TestAtomicEditCommands(unittest.TestCase):
    def test_add_picture_bw_fade_question_color_audio(self):
        tl = {
            "preset": "alexandra_reel",
            "clips": [{"path": "a.mp4", "start_sec": 0.0, "duration_sec": 10.0}],
        }
        r1 = edit_add_picture(tl, "photo.jpg", 2.0, 5.0, layout="polaroid", caption="Cluj", ken_burns="in")
        self.assertEqual(r1["picture_count"], 1)
        self.assertEqual(tl["pictures"][0]["layout"], "polaroid")

        r2 = edit_add_bw_fade(tl, start_sec=6.0, end_sec=9.0, mode="to_bw_and_back", bw_style="noir", intro_sec=0.5)
        self.assertEqual(tl["bw_fade_in_sec"], 0.5)
        self.assertEqual(len(tl["color_fades"]), 1)
        self.assertEqual(tl["color_fades"][0]["bw_style"], "noir")

        r3 = edit_add_question(tl, 0.4, 2.5, "Ce facem pentru imunitate?")
        self.assertEqual(r3["question_count"], 1)

        r4 = edit_color_adjust(tl, quick_preset="warm", set_pairs=["bloom=14", "contrast=12"])
        self.assertEqual(r4["color_adjust"]["temperature"], 14)
        self.assertEqual(r4["color_adjust"]["bloom"], 14)
        self.assertEqual(r4["color_adjust"]["contrast"], 12)

        r5 = edit_color_adjust(tl, set_pairs=["saturation=-20"], clip_index=0)
        self.assertEqual(r5["scope"], "clips[0]")
        self.assertEqual(tl["clips"][0]["color_adjust"]["saturation"], -20)

        r6 = edit_audio_settings(tl, voice_enhance="dji_studio", loudnorm="true", music_path="bg.mp3", music_volume=0.25)
        self.assertEqual(tl["voice_enhance"], "dji_studio")
        self.assertEqual(tl["audio"]["volume"], 0.25)
        self.assertIn("audio.volume=0.25", r6["changes"])

    def test_ripple_cut_splits_clip_and_shifts_all_downstream_tracks(self):
        tl = {
            "clips": [{"path": "a.mp4", "start_sec": 10.0, "duration_sec": 10.0, "speed": 1.0}],
            "subtitles": [
                {"start_sec": 0.5, "end_sec": 2.0, "text": "Before"},
                {"start_sec": 3.5, "end_sec": 4.5, "text": "Inside cut -> drop"},
                {"start_sec": 7.0, "end_sec": 9.0, "text": "After -> shift -2s"},
            ],
            "pictures": [
                {"path": "p.jpg", "start_sec": 6.5, "end_sec": 8.5, "layout": "top_card"},
            ],
            "color_fades": [
                {"start_sec": 7.5, "end_sec": 9.5, "mode": "to_bw_and_back"},
            ],
        }
        # Cut [3.0, 5.0] (2.0s) out of the middle of the 10s clip
        res = edit_ripple_cut_range(tl, 3.0, 5.0)
        self.assertEqual(res["removed_sec"], 2.0)
        self.assertEqual(len(tl["clips"]), 2)
        # Left clip: src 10.0, dur 3.0; Right clip: src 15.0, dur 5.0
        self.assertAlmostEqual(tl["clips"][0]["start_sec"], 10.0, places=3)
        self.assertAlmostEqual(tl["clips"][0]["duration_sec"], 3.0, places=3)
        self.assertAlmostEqual(tl["clips"][1]["start_sec"], 15.0, places=3)
        self.assertAlmostEqual(tl["clips"][1]["duration_sec"], 5.0, places=3)

        # Subtitles: middle dropped, downstream shifted by -2.0s
        self.assertEqual(len(tl["subtitles"]), 2)
        self.assertEqual(tl["subtitles"][0]["text"], "Before")
        self.assertAlmostEqual(tl["subtitles"][1]["start_sec"], 5.0, places=3)
        self.assertAlmostEqual(tl["subtitles"][1]["end_sec"], 7.0, places=3)

        # Pictures & color_fades shifted by -2.0s
        self.assertAlmostEqual(tl["pictures"][0]["start_sec"], 4.5, places=3)
        self.assertAlmostEqual(tl["pictures"][0]["end_sec"], 6.5, places=3)
        self.assertAlmostEqual(tl["color_fades"][0]["start_sec"], 5.5, places=3)
        self.assertAlmostEqual(tl["color_fades"][0]["end_sec"], 7.5, places=3)

    def test_cli_edit_chain_and_check_strict(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "v.mp4")
            pic = os.path.join(tmpdir, "p.jpg")
            _write_clip(vid, duration_sec=6.0)
            Image.new("RGB", (300, 300), (200, 80, 60)).save(pic)

            tl_path = os.path.join(tmpdir, "reel.json")
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "preset": "alexandra_reel",
                        "subtitles": [{"start_sec": 4.0, "end_sec": 5.5, "text": "După tăietură"}],
                        "clips": [{"path": vid, "start_sec": 0.0, "duration_sec": 6.0}],
                    },
                    f,
                )

            cmds = [
                ["edit", "add-picture", "-t", tl_path, "-p", pic, "--start", "3.0", "--end", "5.0", "--layout", "polaroid", "--caption", "Test"],
                ["edit", "add-bw-fade", "-t", tl_path, "--start", "0.5", "--end", "1.5", "--mode", "to_bw_and_back"],
                ["edit", "cut-range", "-t", tl_path, "--start", "1.8", "--end", "2.8"],
                ["edit", "color", "-t", tl_path, "--quick-preset", "cinema", "--set", "temperature=-8"],
                ["edit", "audio", "-t", tl_path, "--voice", "dji_studio"],
                ["check", "-t", tl_path, "--strict"],
            ]
            for c in cmds:
                r = subprocess.run([sys.executable, cli_script] + c, capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, f"Command {c} failed:\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")

            with open(tl_path, "r", encoding="utf-8") as f:
                final_tl = json.load(f)
            # Picture shifted from 3.0-5.0 -> 2.0-4.0 after cutting [1.8, 2.8]
            self.assertAlmostEqual(final_tl["pictures"][0]["start_sec"], 2.0, places=2)
            self.assertAlmostEqual(final_tl["subtitles"][0]["start_sec"], 3.0, places=2)

    def test_cpu_and_memory_efficiency_large_ripple_cut(self):
        tl = {
            "clips": [{"path": "a.mp4", "start_sec": i * 5.0, "duration_sec": 5.0} for i in range(100)],
            "subtitles": [{"start_sec": i * 0.5, "end_sec": i * 0.5 + 0.4, "text": f"Sub {i}"} for i in range(1000)],
            "pictures": [{"path": "p.jpg", "start_sec": i * 10.0, "end_sec": i * 10.0 + 3.0} for i in range(50)],
        }
        tracemalloc.start()
        t0 = time.perf_counter()
        res = edit_ripple_cut_range(tl, 50.0, 75.0)
        ms = (time.perf_counter() - t0) * 1000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(res["removed_sec"], 25.0)
        self.assertLess(ms, 20.0, f"Ripple cut took {ms:.2f}ms")
        self.assertLess(peak_b / 1024.0, 1024.0, f"Peak RAM {peak_b/1024:.1f}KB")

    def test_edit_reframe_and_clip_cli_and_bright_bg_subtitle_contrast(self):
        import numpy as np
        from transitions_and_fx import composite_subtitle_on_frame

        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            tl_path = os.path.join(tmpdir, "tl.json")
            tl = {
                "preset": "alexandra_reel",
                "clips": [
                    {"path": "a.mp4", "start_sec": 0.0, "duration_sec": 4.0},
                    {"path": "a.mp4", "start_sec": 5.0, "duration_sec": 4.0},
                ],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f)

            r1 = subprocess.run(
                [sys.executable, cli_script, "edit", "reframe", "-t", tl_path, "--mode", "track_face"],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = subprocess.run(
                [sys.executable, cli_script, "edit", "clip", "-t", tl_path, "-i", "1", "--j-cut", "0.30", "--crop-scale", "1.22"],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)

            with open(tl_path, "r", encoding="utf-8") as f:
                updated = json.load(f)
            self.assertEqual(updated["auto_reframe"], "track_face")
            self.assertAlmostEqual(updated["clips"][1]["j_cut_sec"], 0.30, places=2)
            self.assertAlmostEqual(updated["clips"][1]["crop_scale"], 1.22, places=2)

            # Verify bright-background auto-contrast halo boosts contrast on snow while leaving dark frames untouched
            cues = [{"start_sec": 0.0, "end_sec": 2.0, "text": "Contrast clar pe zăpadă"}]
            snow_frm = np.full((640, 360, 3), 238, dtype=np.uint8)
            snow_out = composite_subtitle_on_frame(snow_frm, 1.0, cues, default_style="clean_minimal", default_y_pct=50)
            self.assertLess(int(snow_out[280:360, 20:340].min()), 145, "Expected dark contrast halo behind white text on snow")
            self.assertGreater(int(snow_out[280:360, 20:340].max()), 240, "Expected crisp white subtitle glyphs")

            dark_frm = np.full((640, 360, 3), 38, dtype=np.uint8)
            dark_out = composite_subtitle_on_frame(dark_frm, 1.0, cues, default_style="clean_minimal", default_y_pct=50)
            self.assertEqual(int(dark_out[10, 10, 0]), 38)

    def test_edit_batch_atomic_commit_and_rollback(self):
        tl = {
            "preset": "alexandra_reel",
            "clips": [
                {"path": "a.mp4", "start_sec": 0.0, "duration_sec": 6.0},
                {"path": "a.mp4", "start_sec": 7.0, "duration_sec": 6.0},
            ],
            "subtitles": [
                {"start_sec": 0.5, "end_sec": 2.0, "text": "Salut prieteni"},
                {"start_sec": 2.5, "end_sec": 4.5, "text": "Asta e secretul"},
                {"start_sec": 6.5, "end_sec": 9.0, "text": "Încă o propoziție"},
            ],
        }
        ops = [
            {"action": "audio", "voice": "ai_studio", "loudnorm": True},
            {"action": "color", "quick_preset": "cinema", "set": {"contrast": 10}},
            {"action": "zoom-phrase", "phrase": "secretul", "scale": 1.25},
            {"action": "reframe", "mode": "track_face"},
            {"action": "clip", "index": 1, "j_cut_sec": 0.25, "crop_scale": 1.2},
            {"action": "add_question", "start": 0.2, "end": 1.8, "text": "Ce facem?"},
        ]
        res = edit_batch(tl, ops)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["ops_count"], 6)
        self.assertEqual(tl["voice_enhance"], "ai_studio")
        self.assertEqual(tl["color_adjust"]["contrast"], 10)
        self.assertEqual(len(tl["zoom_moments"]), 1)
        self.assertEqual(tl["auto_reframe"], "track_face")
        self.assertAlmostEqual(tl["clips"][1]["j_cut_sec"], 0.25, places=2)
        self.assertEqual(len(tl["questions"]), 1)

        # Atomic rollback: if op #2 fails, op #1 must NOT mutate `tl`
        snapshot = json.dumps(tl, sort_keys=True)
        bad_ops = [
            {"action": "audio", "voice": "subtle"},
            {"action": "zoom-phrase", "phrase": "fraza inexistenta xyz"},
        ]
        with self.assertRaises(ValueError):
            edit_batch(tl, bad_ops)
        self.assertEqual(json.dumps(tl, sort_keys=True), snapshot)

    def test_cli_edit_batch_json_file_and_stdin(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = os.path.join(tmpdir, "v.mp4")
            _write_clip(vid, duration_sec=6.0)
            tl_path = os.path.join(tmpdir, "reel.json")
            base_tl = {
                "preset": "alexandra_reel",
                "subtitles": [
                    {"start_sec": 0.5, "end_sec": 2.0, "text": "Prima frază"},
                    {"start_sec": 3.0, "end_sec": 5.0, "text": "A doua frază"},
                ],
                "clips": [{"path": vid, "start_sec": 0.0, "duration_sec": 6.0}],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(base_tl, f)

            # 1) --ops as JSON file
            ops_file = os.path.join(tmpdir, "ops.json")
            with open(ops_file, "w", encoding="utf-8") as f:
                json.dump([
                    {"action": "audio", "voice": "dji_studio"},
                    {"action": "zoom-phrase", "phrase": "prima fraza", "scale": 1.24},
                    {"action": "reframe", "mode": "gentle"},
                ], f)
            r1 = subprocess.run(
                [sys.executable, cli_script, "edit", "batch", "-t", tl_path, "--ops", ops_file],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            out1 = json.loads(r1.stdout)
            self.assertEqual(out1["ops_count"], 3)

            # 2) --ops via stdin '-'
            stdin_ops = json.dumps([
                {"action": "clip", "index": 0, "crop_scale": 1.18},
                {"action": "color", "set": ["brightness=6"]},
            ])
            r2 = subprocess.run(
                [sys.executable, cli_script, "edit", "batch", "-t", tl_path, "--ops", "-"],
                input=stdin_ops, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)

            # 3) Failing batch must leave timeline on disk untouched
            with open(tl_path, "r", encoding="utf-8") as f:
                before_fail = f.read()
            r_bad = subprocess.run(
                [sys.executable, cli_script, "edit", "batch", "-t", tl_path, "--ops",
                 json.dumps([{"action": "audio", "voice": "subtle"}, {"action": "unknown-op"}])],
                capture_output=True, text=True, timeout=20,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            with open(tl_path, "r", encoding="utf-8") as f:
                after_fail = f.read()
            self.assertEqual(after_fail, before_fail)

            final_tl = json.loads(before_fail)
            self.assertEqual(final_tl["voice_enhance"], "dji_studio")
            self.assertEqual(final_tl["auto_reframe"], "gentle")
            self.assertAlmostEqual(final_tl["clips"][0]["crop_scale"], 1.18, places=2)
            self.assertEqual(final_tl["color_adjust"]["brightness"], 6)


if __name__ == "__main__":
    unittest.main()
