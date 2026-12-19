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

from ai_workflow import (
    build_auto_draft_timeline,
    compute_speech_segments,
    detect_retake_candidates,
    parse_cut_ranges,
    remap_cues_to_segments,
)


def _write_test_video(path, w=360, h=640, fps=25, duration_sec=6.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    n = int(round(fps * duration_sec))
    for i in range(n):
        frm = np.full((h, w, 3), (60, 120, 180), dtype=np.uint8)
        cv2.circle(frm, (w // 2, int(h * 0.4)), 55, (200, 180, 90), -1)
        writer.write(frm)
    writer.release()


class TestAutoDraftWorkflow(unittest.TestCase):
    def test_speech_segments_trims_leading_trailing_and_internal_pauses(self):
        silences = [
            {"start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0},     # leading
            {"start_sec": 5.0, "end_sec": 5.4, "duration_sec": 0.4},     # short breath (< min_pause) -> keep!
            {"start_sec": 8.0, "end_sec": 10.5, "duration_sec": 2.5},    # long pause -> cut!
            {"start_sec": 15.0, "end_sec": 18.0, "duration_sec": 3.0},   # trailing
        ]
        segs = compute_speech_segments(18.0, silences=silences, min_pause_sec=0.90, pad_sec=0.20)
        self.assertEqual(len(segs), 2)
        # Leading trimmed with 0.2s pad -> starts at 1.80, ends at 8.20
        self.assertAlmostEqual(segs[0][0], 1.8, places=2)
        self.assertAlmostEqual(segs[0][1], 8.2, places=2)
        # Second segment starts at 10.30, ends at 15.20
        self.assertAlmostEqual(segs[1][0], 10.3, places=2)
        self.assertAlmostEqual(segs[1][1], 15.2, places=2)

    def test_retake_detection_and_auto_drop(self):
        segments = [(1.0, 4.0), (5.5, 9.0), (10.5, 14.0)]
        cues = [
            {"start_sec": 1.2, "end_sec": 3.5, "text": "Salut! Astăzi vorbim despre imunitate"},
            {"start_sec": 5.7, "end_sec": 8.5, "text": "Salut, astazi vorbim despre imunitate și vitamine"},
            {"start_sec": 10.7, "end_sec": 13.5, "text": "Primul pas este somnul odihnitor"},
        ]
        retakes = detect_retake_candidates(segments, cues)
        self.assertEqual(len(retakes), 1)
        self.assertEqual(retakes[0]["earlier_index"], 0)
        self.assertEqual(retakes[0]["later_index"], 1)

        # With drop_retakes=True, segment 0 is dropped and cues shift cleanly to t=0
        tl, summary = build_auto_draft_timeline(
            "dummy.mp4",
            duration_sec=15.0,
            silences=[
                {"start_sec": 0.0, "end_sec": 1.18, "duration_sec": 1.18},
                {"start_sec": 3.82, "end_sec": 5.68, "duration_sec": 1.86},
                {"start_sec": 8.82, "end_sec": 10.68, "duration_sec": 1.86},
                {"start_sec": 13.82, "end_sec": 15.0, "duration_sec": 1.18},
            ],
            cues=cues,
            drop_retakes=True,
        )
        self.assertEqual(summary["dropped_retakes_count"], 1)
        self.assertEqual(len(tl["clips"]), 2)
        self.assertEqual(len(tl["subtitles"]), 2)
        # First surviving subtitle shifted from 5.7s (in seg starting at 5.5s) -> ~0.2s
        self.assertAlmostEqual(tl["subtitles"][0]["start_sec"], 0.2, places=1)
        # Consecutive crops must never be identical
        self.assertNotEqual(tl["clips"][0]["crop_scale"], tl["clips"][1]["crop_scale"])

    def test_ripple_subtitle_remapping_and_cut_ranges(self):
        cues = [
            {"start_sec": 0.5, "end_sec": 1.8, "text": "Prima propoziție"},
            {"start_sec": 3.0, "end_sec": 4.5, "text": "Tăiată în pauză"},
            {"start_sec": 6.2, "end_sec": 7.8, "text": "A doua propoziție", "color": "#FFFFFF"},
        ]
        segs = [(0.0, 2.0), (6.0, 8.0)]
        remapped = remap_cues_to_segments(cues, segs)
        self.assertEqual(len(remapped), 2)
        self.assertAlmostEqual(remapped[0]["start_sec"], 0.5, places=3)
        # Cue at 6.2-7.8 in segment starting at 6.0 -> tl 2.2-3.8
        self.assertAlmostEqual(remapped[1]["start_sec"], 2.2, places=3)
        self.assertAlmostEqual(remapped[1]["end_sec"], 3.8, places=3)
        self.assertEqual(remapped[1]["color"], "#FFFFFF")

        parsed = parse_cut_ranges("0.0-1.5, 4.0-5.0, 1.0-2.0")
        self.assertEqual(parsed, [(0.0, 2.0), (4.0, 5.0)])

    def test_cli_draft_from_analysis_and_end_to_end_render(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "raw_take.mp4")
            _write_test_video(vid_path, w=360, h=640, fps=25, duration_sec=6.0)

            analysis_path = os.path.join(tmpdir, "analysis.json")
            analysis_data = {
                "status": "ok",
                "media": {"path": vid_path, "duration_sec": 6.0, "width": 360, "height": 640, "fps": 25.0},
                "silences": [
                    {"start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0},
                    {"start_sec": 2.6, "end_sec": 4.0, "duration_sec": 1.4},
                    {"start_sec": 5.5, "end_sec": 6.0, "duration_sec": 0.5},
                ],
                "cues": [
                    {"start_sec": 1.1, "end_sec": 2.3, "text": "Primul segment"},
                    {"start_sec": 4.1, "end_sec": 5.2, "text": "Al doilea segment"},
                ],
            }
            with open(analysis_path, "w", encoding="utf-8") as f:
                json.dump(analysis_data, f)

            draft_json = os.path.join(tmpdir, "draft.json")
            res = subprocess.run(
                [
                    sys.executable,
                    cli_script,
                    "draft",
                    "--analysis",
                    analysis_path,
                    "--preset",
                    "alexandra_reel",
                    "--output",
                    draft_json,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"draft failed:\n{res.stderr}")
            summary = json.loads(res.stdout)
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["clip_count"], 2)
            self.assertEqual(summary["subtitle_count"], 2)
            self.assertGreater(summary["time_saved_sec"], 1.5)
            # Verify draft summary is token-lean (< 1200 chars ~ 300 tokens)
            self.assertLess(len(res.stdout), 1200)

            # Render the auto-drafted timeline directly to verify 100% compatibility
            out_mp4 = os.path.join(tmpdir, "draft_out.mp4")
            ren = subprocess.run(
                [sys.executable, cli_script, "render", "--timeline", draft_json, "--output", out_mp4, "--preview"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(ren.returncode, 0, f"render failed:\n{ren.stderr}")
            ren_data = json.loads(ren.stdout)
            self.assertTrue(ren_data["validation"]["passed"])
            # Note: alexandra_reel has intentional 0.65s fade_out_sec to black at the very end
            self.assertLessEqual(ren_data["validation"]["metrics"]["black_frames_count"], 6)

    def test_cpu_and_memory_efficiency_large_1hour_timeline(self):
        """Stress test: 1-hour video with 200 silences and 1,000 cues must draft in <50ms and <3MB RAM."""
        silences = [
            {"start_sec": i * 18.0, "end_sec": i * 18.0 + 2.5, "duration_sec": 2.5}
            for i in range(200)
        ]
        cues = [
            {"start_sec": i * 3.5 + 0.2, "end_sec": i * 3.5 + 2.8, "text": f"Cuvânt test numărul {i}"}
            for i in range(1000)
        ]
        t0 = time.perf_counter()
        tl, summary = build_auto_draft_timeline("hour_clip.mp4", 3600.0, silences=silences, cues=cues)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        tracemalloc.start()
        build_auto_draft_timeline("hour_clip.mp4", 3600.0, silences=silences, cues=cues)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertGreater(summary["clip_count"], 150)
        self.assertGreater(summary["subtitle_count"], 500)
        self.assertLess(elapsed_ms, 50.0, f"Auto-draft took {elapsed_ms:.1f}ms (expected <50ms)")
        self.assertLess(peak_bytes / (1024 * 1024), 3.0, f"Peak memory {peak_bytes / (1024*1024):.2f}MB (expected <3MB)")

    def test_blooper_chatter_detection_and_drop_flag(self):
        silences = [
            {"start_sec": 3.0, "end_sec": 4.5, "duration_sec": 1.5},
            {"start_sec": 8.0, "end_sec": 9.5, "duration_sec": 1.5},
            {"start_sec": 13.0, "end_sec": 14.5, "duration_sec": 1.5},
            {"start_sec": 18.0, "end_sec": 19.5, "duration_sec": 1.5},
        ]
        cues = [
            {"start_sec": 0.4, "end_sec": 2.6, "text": "A, încă o dată, stai că doi, trei și..."},
            {"start_sec": 4.8, "end_sec": 7.6, "text": "Vitamina D susține imunitatea zilnic."},
            {"start_sec": 9.8, "end_sec": 12.6, "text": "One more time, let's try again."},
            {"start_sec": 14.8, "end_sec": 17.6, "text": "Doza recomandată este după masă."},
            {"start_sec": 19.8, "end_sec": 22.4, "text": "E ok? Nu, nu ești bun, hai încă o dată."},
        ]
        # Default (drop_bloopers=False): flags bloopers without dropping (backward-compatible)
        tl_keep, sum_keep = build_auto_draft_timeline(
            "clip.mp4", 23.0, silences=silences, cues=cues, drop_retakes=True, drop_bloopers=False
        )
        self.assertEqual(sum_keep["clip_count"], 5)
        self.assertEqual(sum_keep["dropped_bloopers_count"], 0)
        self.assertEqual(len(sum_keep["blooper_candidates"]), 3)
        flagged_idx = [b["segment_index"] for b in sum_keep["blooper_candidates"]]
        self.assertEqual(flagged_idx, [0, 2, 4])
        self.assertIn("inca o data", sum_keep["blooper_candidates"][0]["matched_phrases"])
        self.assertIn("one more time", sum_keep["blooper_candidates"][1]["matched_phrases"])
        self.assertIn("e ok", sum_keep["blooper_candidates"][2]["matched_phrases"])

        # With drop_bloopers=True: drops all 3 chatter segments and remaps surviving subtitles
        tl_drop, sum_drop = build_auto_draft_timeline(
            "clip.mp4", 23.0, silences=silences, cues=cues, drop_retakes=True, drop_bloopers=True
        )
        self.assertEqual(sum_drop["clip_count"], 2)
        self.assertEqual(sum_drop["dropped_bloopers_count"], 3)
        self.assertEqual(sum_drop["blooper_candidates"], [])
        texts = [c["text"] for c in tl_drop["subtitles"]]
        self.assertEqual(texts, ["Vitamina D susține imunitatea zilnic.", "Doza recomandată este după masă."])


if __name__ == "__main__":
    unittest.main()
