import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import (
    check_timeline,
    edit_broll_phrase,
    edit_cut_phrase,
    edit_hook_phrase,
    edit_zoom_phrase,
    find_phrase_in_timeline,
)


def _sample_ro_timeline(video_path="dummy.mp4"):
    return {
        "resolution": "9:16",
        "fps": 25,
        "clips": [
            {"path": video_path, "start_sec": 0.0, "duration_sec": 10.0, "crop_scale": 1.0},
        ],
        "subtitles": [
            {"start_sec": 0.5, "end_sec": 2.0, "text": "Salutare tuturor!"},
            {"start_sec": 2.1, "end_sec": 4.2, "text": "Astăzi vorbim despre vitamina D"},
            {"start_sec": 4.5, "end_sec": 6.5, "text": "și cum ne susține imunitatea"},
            {"start_sec": 7.0, "end_sec": 9.2, "text": "în sezonul rece."},
        ],
    }


class TestTranscriptNativeEditing(unittest.TestCase):
    def test_diacritic_insensitive_phrase_matching(self):
        tl = _sample_ro_timeline()
        # Query without Romanian diacritics must still match "Astăzi vorbim despre vitamina D"
        m = find_phrase_in_timeline(tl, "astazi vorbim despre vitamina d")
        self.assertGreaterEqual(m["score"], 0.90)
        self.assertAlmostEqual(m["start_sec"], 2.1, places=1)
        self.assertAlmostEqual(m["end_sec"], 4.2, places=1)

        # Missing phrase raises helpful ValueError
        with self.assertRaises(ValueError):
            find_phrase_in_timeline(tl, "complet inexistent altceva")

    def test_cut_zoom_broll_and_hook_phrase_mutations(self):
        tl = _sample_ro_timeline("clip_a.mp4")

        # 1. Zoom on spoken phrase
        rz = edit_zoom_phrase(tl, "sustine imunitatea", scale=1.30)
        self.assertEqual(rz["zoom_count"], 1)
        self.assertGreaterEqual(tl["zoom_moments"][0]["start_sec"], 4.5)

        # 2. B-roll synced to spoken phrase
        rb = edit_broll_phrase(tl, "sezonul rece", path="snow.mp4", layout="fullscreen")
        self.assertEqual(rb["b_roll_count"], 1)
        self.assertGreaterEqual(tl["b_roll"][0]["start_sec"], 7.0)

        # 3. Cut middle spoken phrase -> splits clip & ripple-shifts zoom + B-roll earlier!
        rc = edit_cut_phrase(tl, "Astazi vorbim despre vitamina D", pad_sec=0.05)
        self.assertEqual(len(tl["clips"]), 2)
        self.assertGreater(rc["removed_sec"], 1.8)
        self.assertLessEqual(tl["zoom_moments"][0]["start_sec"], 3.55)
        self.assertLess(tl["b_roll"][0]["start_sec"], 5.8)

        # 4. Hook phrase -> copies "in sezonul rece" to t=0.0 and shifts all tracks forward
        old_zoom_start = tl["zoom_moments"][0]["start_sec"]
        rh = edit_hook_phrase(tl, "sezonul rece", pad_sec=0.10, transition="dip_to_black")
        self.assertEqual(len(tl["clips"]), 3)
        self.assertGreater(rh["hook_duration_sec"], 0.4)
        self.assertGreater(tl["zoom_moments"][0]["start_sec"], old_zoom_start + 0.3)
        self.assertAlmostEqual(tl["subtitles"][0]["start_sec"], 0.0, places=1)

    def test_performance_and_memory_1000_word_transcript(self):
        subs = [
            {"start_sec": i * 1.0, "end_sec": i * 1.0 + 0.9, "text": f"cuvant{i} exemplu test {i}"}
            for i in range(250)
        ]
        tl = {"clips": [{"path": "x.mp4", "start_sec": 0.0, "duration_sec": 250.0}], "subtitles": subs}
        tracemalloc.start()
        t0 = time.perf_counter()
        m = find_phrase_in_timeline(tl, "cuvant210 exemplu test")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertAlmostEqual(m["start_sec"], 210.0, places=1)
        self.assertLess(elapsed_ms, 150.0, f"Phrase search too slow: {elapsed_ms:.1f}ms")
        self.assertLess(peak_b, 2 * 1024 * 1024, f"Phrase search RAM too high: {peak_b} bytes")

    def test_hyphenated_romanian_matched_text_and_non_overlapping_hook_subs(self):
        tl = {
            "resolution": "9:16",
            "fps": 25,
            "clips": [
                {"path": "c0053.mp4", "start_sec": 22.34, "duration_sec": 7.97, "crop_scale": 1.16},
                {"path": "c0053.mp4", "start_sec": 44.79, "duration_sec": 2.52, "crop_scale": 1.16},
            ],
            "subtitles": [
                {"start_sec": 0.18, "end_sec": 0.83, "text": "Nu uite-o pe"},
                {"start_sec": 0.80, "end_sec": 1.45, "text": "asta!"},
                {"start_sec": 8.36, "end_sec": 9.01, "text": "N-o putut să"},
                {"start_sec": 8.88, "end_sec": 10.20, "text": "aștepte până mă termină."},
            ],
        }
        m1 = find_phrase_in_timeline(tl, "Nu uite-o pe asta")
        self.assertEqual(m1["matched_text"], "Nu uite-o pe asta!")
        m2 = find_phrase_in_timeline(tl, "N-o putut să aștepte până mă termină")
        self.assertEqual(m2["matched_text"], "N-o putut să aștepte până mă termină.")

        edit_hook_phrase(tl, "N-o putut să aștepte până mă termină", transition="dip_to_black")
        subs = tl["subtitles"]
        for i in range(len(subs) - 1):
            self.assertLess(
                subs[i]["end_sec"],
                subs[i + 1]["start_sec"],
                f"Subtitles {i} and {i+1} overlap: {subs[i]} vs {subs[i+1]}",
            )


if __name__ == "__main__":
    unittest.main()
