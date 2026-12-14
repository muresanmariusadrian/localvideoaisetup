import os
import sys
import unittest
import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from motion_blur import (
    MOTION_BLUR_MODES,
    parse_motion_blur_config,
    motion_blur_cache_tag,
    OpticalFlowMotionBlur,
)


def _psnr(img_a, img_b):
    mse = float(np.mean((img_a.astype(np.float32) - img_b.astype(np.float32)) ** 2))
    if mse < 1e-9:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _make_moving_bar_triplet(w=480, h=270, dx=16):
    """Creates 3 frames (prev, curr, next) with a crisp moving bright bar over a detailed static background."""
    rng = np.random.default_rng(7)
    bg = np.full((h, w, 3), 50, dtype=np.uint8)
    # Detailed static checkerboard grid in upper half so static sharpness is easily measured
    for y in range(0, 100, 16):
        for x in range(0, w, 16):
            if ((x // 16) + (y // 16)) % 2 == 0:
                bg[y : y + 16, x : x + 16] = (110, 125, 140)
    bg = np.clip(bg.astype(np.int16) + rng.integers(-4, 5, size=(h, w, 3)), 0, 255).astype(np.uint8)

    frames = []
    cx_base = w // 2
    for step in (-1, 0, 1):
        f = bg.copy()
        cx = cx_base + step * dx
        cv2.rectangle(f, (cx - 24, 130), (cx + 24, 240), (235, 240, 245), -1)
        frames.append(f)
    return frames[0], frames[1], frames[2]


class TestMotionBlur(unittest.TestCase):
    def test_parse_config_and_cache_tag(self):
        self.assertIsNone(parse_motion_blur_config(None))
        self.assertIsNone(parse_motion_blur_config(False))
        self.assertIsNone(parse_motion_blur_config("off"))
        self.assertIsNone(parse_motion_blur_config(0))

        for mode in MOTION_BLUR_MODES:
            cfg = parse_motion_blur_config(mode)
            self.assertIsNotNone(cfg)
            self.assertGreater(cfg["shutter_angle"], 0.0)

        custom = parse_motion_blur_config({"shutter_angle": 180, "samples": 8, "quality": "fast"})
        self.assertEqual(custom["samples"], 9)  # Rounded up to odd
        self.assertNotEqual(motion_blur_cache_tag("subtle"), motion_blur_cache_tag("cinema"))
        self.assertEqual(motion_blur_cache_tag(None), "nomb")

    def test_static_scene_bypass_preserves_sharpness(self):
        prev_f, curr_f, _ = _make_moving_bar_triplet(dx=0)
        mb = OpticalFlowMotionBlur(curr_f.shape[1], curr_f.shape[0], "cinema")
        out = mb.blur_frame(prev_f, curr_f, curr_f)
        self.assertGreater(_psnr(curr_f, out), 55.0)

    def test_directional_blur_scales_with_shutter_angle_and_preserves_static_bg(self):
        prev_f, curr_f, next_f = _make_moving_bar_triplet(w=480, h=270, dx=16)

        mb90 = OpticalFlowMotionBlur(480, 270, {"shutter_angle": 90, "samples": 9, "quality": "cinema"})
        mb180 = OpticalFlowMotionBlur(480, 270, {"shutter_angle": 180, "samples": 9, "quality": "cinema"})
        mb360 = OpticalFlowMotionBlur(480, 270, {"shutter_angle": 360, "samples": 11, "quality": "cinema"})

        out90 = mb90.blur_frame(prev_f, curr_f, next_f)
        out180 = mb180.blur_frame(prev_f, curr_f, next_f)
        out360 = mb360.blur_frame(prev_f, curr_f, next_f)

        # 1. Static textured upper region (y: 0..95) must remain razor-sharp
        bg_psnr = _psnr(curr_f[:95, :], out180[:95, :])
        self.assertGreater(bg_psnr, 45.0, f"Static background lost sharpness (PSNR={bg_psnr:.2f} dB)")

        # 2. Moving bar horizontal edge gradient must decrease monotonically with shutter angle
        def _edge_energy(frame):
            band = cv2.cvtColor(frame[140:230, 180:300], cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
            return float(np.mean(gx * gx))

        e_orig = _edge_energy(curr_f)
        e_90 = _edge_energy(out90)
        e_180 = _edge_energy(out180)
        e_360 = _edge_energy(out360)
        self.assertGreater(e_orig, e_90 * 1.15, f"90deg blur too weak: orig={e_orig:.1f}, 90={e_90:.1f}")
        self.assertGreater(e_90, e_180 * 1.10, f"180deg not smoother than 90deg: 90={e_90:.1f}, 180={e_180:.1f}")
        self.assertGreater(e_180, e_360 * 1.05, f"360deg not smoother than 180deg: 180={e_180:.1f}, 360={e_360:.1f}")

    def test_scene_cut_guard_skips_garbage_smear(self):
        prev_f, curr_f, _ = _make_moving_bar_triplet(w=480, h=270, dx=14)
        rng = np.random.default_rng(99)
        cut_next = rng.integers(0, 256, size=curr_f.shape, dtype=np.uint8)
        mb = OpticalFlowMotionBlur(480, 270, "cinema")
        out = mb.blur_frame(prev_f, curr_f, cut_next)
        # Scene cut guard should leave curr_f untouched
        self.assertGreater(_psnr(curr_f, out), 55.0)


if __name__ == "__main__":
    unittest.main()
