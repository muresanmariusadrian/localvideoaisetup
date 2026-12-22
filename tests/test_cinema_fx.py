import json
import os
import sys
import tempfile
import unittest
import numpy as np

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
REFS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "references")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from transitions_and_fx import apply_color_adjust, has_active_color_adjust, load_cube_lut
from video_studio_cli import build_voice_enhance_filter


def _make_portrait_frame(h=320, w=180):
    """Synthetic 9:16 portrait frame with bright highlight patch, midtone center, and dark shadow."""
    frame = np.full((h, w, 3), 90, dtype=np.uint8)
    # Bright window highlight at upper-left
    frame[20:90, 15:65] = (235, 240, 248)
    # Skin-like midtone center
    frame[95:195, 55:125] = (128, 152, 188)
    # Deep shadow at bottom-right
    frame[230:300, 115:170] = (18, 22, 26)
    return frame


def _write_test_cube(path, size=9, red_boost=1.0, blue_boost=1.0):
    with open(path, "w", encoding="utf-8") as f:
        f.write("TITLE \"UnitTestLUT\"\n")
        f.write(f"LUT_3D_SIZE {size}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n")
        for bi in range(size):
            b = bi / (size - 1)
            for gi in range(size):
                g = gi / (size - 1)
                for ri in range(size):
                    r = ri / (size - 1)
                    ro = min(1.0, r * red_boost)
                    bo = min(1.0, b * blue_boost)
                    f.write(f"{ro:.6f} {g:.6f} {bo:.6f}\n")


class TestCinemaFXAndVoice(unittest.TestCase):
    def test_has_active_color_adjust_new_keys(self):
        self.assertFalse(has_active_color_adjust({}))
        self.assertFalse(has_active_color_adjust({"bloom": 0, "vignette": 0, "film_grain": 0}))
        for cfg in (
            {"bloom": 14},
            {"halation": 12},
            {"vignette": 18},
            {"film_grain": 10},
            {"shadow_tint": "cool_slate"},
            {"highlight_tint": "#FFF0DC", "highlight_tint_strength": 15},
            {"lut_path": "dummy.cube", "lut_strength": 50},
        ):
            self.assertTrue(has_active_color_adjust(cfg), f"Expected active for {cfg}")

    def test_bloom_and_halation(self):
        src = _make_portrait_frame()
        out = apply_color_adjust(src, {"bloom": 25, "halation": 20})
        self.assertEqual(out.shape, src.shape)
        self.assertEqual(out.dtype, np.uint8)
        # Adjacent halo around bright patch should brighten slightly
        self.assertGreater(float(out[92:102, 20:60].mean()), float(src[92:102, 20:60].mean()))
        # Red channel halo > blue channel halo due to warm halation
        diff = out.astype(np.int16) - src.astype(np.int16)
        self.assertGreater(float(diff[92:102, 20:60, 2].mean()), float(diff[92:102, 20:60, 0].mean()))

    def test_vignette_darkens_corners_not_center(self):
        src = np.full((320, 180, 3), 160, dtype=np.uint8)
        out = apply_color_adjust(src, {"vignette": 40})
        center_val = float(out[140, 90].mean())
        corner_val = float(out[5, 5].mean())
        self.assertGreaterEqual(center_val, 158.0)
        self.assertLess(corner_val, center_val - 10.0)

    def test_film_grain_animated_and_deterministic(self):
        src = np.full((256, 256, 3), 128, dtype=np.uint8)
        f0_a = apply_color_adjust(src, {"film_grain": 25}, frame_idx=0)
        f0_b = apply_color_adjust(src, {"film_grain": 25}, frame_idx=0)
        f1 = apply_color_adjust(src, {"film_grain": 25}, frame_idx=1)
        np.testing.assert_array_equal(f0_a, f0_b)
        self.assertGreater(float(np.abs(f0_a.astype(np.int16) - f1.astype(np.int16)).mean()), 0.5)
        self.assertGreater(float(np.std(f0_a)), 1.0)

    def test_split_toning_presets_and_hex(self):
        src = _make_portrait_frame()
        out = apply_color_adjust(
            src,
            {
                "shadow_tint": "cool_slate",
                "shadow_tint_strength": 35,
                "highlight_tint": "warm_cream",
                "highlight_tint_strength": 30,
            },
        )
        # In shadow region, blue increases relative to red
        sh_diff = out[240:290, 120:160].astype(np.float32) - src[240:290, 120:160].astype(np.float32)
        self.assertGreater(float(sh_diff[:, :, 0].mean()), float(sh_diff[:, :, 2].mean()))

        out_hex = apply_color_adjust(src, {"shadow_tint": "#224466", "shadow_tint_strength": 25})
        self.assertEqual(out_hex.shape, src.shape)

    def test_cube_3d_lut_identity_and_blend(self):
        src = _make_portrait_frame()
        with tempfile.TemporaryDirectory() as tmpdir:
            id_path = os.path.join(tmpdir, "identity.cube")
            warm_path = os.path.join(tmpdir, "warm.cube")
            _write_test_cube(id_path, size=9, red_boost=1.0, blue_boost=1.0)
            _write_test_cube(warm_path, size=9, red_boost=1.25, blue_boost=0.80)

            parsed = load_cube_lut(id_path)
            self.assertEqual(parsed["size"], 9)

            out_id = apply_color_adjust(src, {"lut_path": id_path, "lut_strength": 100})
            self.assertLessEqual(float(np.abs(out_id.astype(np.int16) - src.astype(np.int16)).max()), 1.0)

            out_half = apply_color_adjust(src, {"lut_path": warm_path, "lut_strength": 50})
            out_full = apply_color_adjust(src, {"lut_path": warm_path, "lut_strength": 100})
            self.assertGreater(float(out_full[120:160, 70:110, 2].mean()), float(out_half[120:160, 70:110, 2].mean()))
            self.assertGreater(float(out_half[120:160, 70:110, 2].mean()), float(src[120:160, 70:110, 2].mean()))

    def test_voice_enhance_filter_modes(self):
        self.assertIsNone(build_voice_enhance_filter(False))
        self.assertIsNone(build_voice_enhance_filter("none"))
        dji = build_voice_enhance_filter(True)
        self.assertIn("highpass=f=80", dji)
        self.assertIn("acompressor=", dji)
        self.assertEqual(dji, build_voice_enhance_filter("dji_studio"))
        sub = build_voice_enhance_filter("subtle")
        self.assertIn("highpass=f=75", sub)

    def test_presets_json_has_alexandra_cinema_window(self):
        presets_path = os.path.join(REFS_DIR, "presets.json")
        with open(presets_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("alexandra_cinema_window", data)
        preset = data["alexandra_cinema_window"]
        self.assertEqual(preset.get("voice_enhance"), "dji_studio")
        ca = preset.get("color_adjust", {})
        self.assertGreater(ca.get("bloom", 0), 0)
        self.assertGreater(ca.get("vignette", 0), 0)
        self.assertGreater(ca.get("film_grain", 0), 0)

    def test_presets_json_alexandra_golden_slate_optical_standard(self):
        presets_path = os.path.join(REFS_DIR, "presets.json")
        with open(presets_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("alexandra_golden_slate", data)
        ca = data["alexandra_golden_slate"].get("color_adjust", {})
        self.assertNotIn("subject_relight", ca)
        self.assertNotIn("lut_path", ca)
        self.assertIn(ca.get("shadow_tint"), ("cool_teal", "cool_slate"))
        self.assertGreater(ca.get("vignette", 0), 0)
        self.assertEqual(data["alexandra_golden_slate"].get("voice_enhance"), "dji_studio")

    def test_cube_lut_cache_invalidates_on_mtime_change(self):
        src = _make_portrait_frame()
        with tempfile.TemporaryDirectory() as tmpdir:
            lut_path = os.path.join(tmpdir, "dynamic.cube")
            _write_test_cube(lut_path, size=9, red_boost=1.0, blue_boost=1.0)
            out_a = apply_color_adjust(src, {"lut_path": lut_path, "lut_strength": 100})
            _write_test_cube(lut_path, size=9, red_boost=1.35, blue_boost=0.70)
            # Ensure mtime strictly advances even on coarse filesystem timestamps
            st = os.stat(lut_path)
            os.utime(lut_path, (st.st_atime + 2.0, st.st_mtime + 2.0))
            out_b = apply_color_adjust(src, {"lut_path": lut_path, "lut_strength": 100})
            self.assertGreater(float(out_b[120:160, 70:110, 2].mean()), float(out_a[120:160, 70:110, 2].mean()) + 10.0)

    def test_light_leak_transition_renders_warm_midpoint(self):
        from transitions_and_fx import render_transition_frames
        a = [np.full((128, 72, 3), 40, dtype=np.uint8) for _ in range(5)]
        b = [np.full((128, 72, 3), 40, dtype=np.uint8) for _ in range(5)]
        out = render_transition_frames(a, b, trans_type="light_leak")
        self.assertEqual(len(out), 5)
        for f in out:
            self.assertEqual(f.shape, (128, 72, 3))
            self.assertEqual(f.dtype, np.uint8)
        mid = out[2].astype(np.float32)
        self.assertGreater(float(mid.mean()), 45.0)
        # Warm amber/gold: red channel exceeds blue channel
        self.assertGreater(float(mid[:, :, 2].mean()), float(mid[:, :, 0].mean()))


if __name__ == "__main__":
    unittest.main()
