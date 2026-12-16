import os
import sys
import unittest
import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from video_masking import (
    MASK_PRESETS,
    parse_mask_config,
    build_alpha_mask,
    CompiledLayerMask,
    estimate_tripod_alignment,
    estimate_seam_exposure_lut,
    layers_cache_tag,
)


def _make_textured_sofa_bg(w=480, h=270, seed=42):
    """Creates a realistic textured static background (sofa + cushions + wall) for clone tests."""
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Wall gradient
    y_grad = np.linspace(165, 195, h, dtype=np.float32)[:, None]
    bg[:, :, 0] = np.clip(y_grad * 0.85, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(y_grad * 0.92, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(y_grad * 0.98, 0, 255).astype(np.uint8)
    # Sofa body
    cv2.rectangle(bg, (30, 120), (w - 30, h - 20), (92, 108, 125), -1)
    # Cushion dividers & subtle texture so optical flow / ECC has real features
    for x in range(40, w - 40, 36):
        cv2.line(bg, (x, 25), (x, 115), (150, 162, 175), 1)
    for y in range(130, h - 25, 22):
        cv2.line(bg, (35, y), (w - 35, y), (82, 98, 115), 1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestVideoMasking(unittest.TestCase):
    def test_parse_presets_and_shapes(self):
        for name in MASK_PRESETS:
            cfg = parse_mask_config(name)
            self.assertIn(cfg["type"], ("vertical_strip", "horizontal_strip"))
            self.assertEqual(cfg["label"], name)

        poly = parse_mask_config({"type": "polygon", "points": [[0.2, 0.1], [0.8, 0.1], [0.7, 0.9]], "feather_px": 12})
        self.assertEqual(poly["type"], "polygon")
        self.assertEqual(poly["feather_px"], 12)

        ell = parse_mask_config({"type": "ellipse", "center": [0.5, 0.5], "radii": [0.2, 0.3]})
        self.assertEqual(ell["type"], "ellipse")

        with self.assertRaises(ValueError):
            parse_mask_config("nonexistent_preset")
        with self.assertRaises(ValueError):
            parse_mask_config({"type": "polygon", "points": [[0.1, 0.1], [0.2, 0.2]]})

    def test_roi_acceleration_bounds(self):
        cm = CompiledLayerMask(600, 400, {"type": "vertical_strip", "x_range": [0.35, 0.65], "feather_px": 8})
        self.assertFalse(cm.empty)
        x0, y0, x1, y1 = cm.roi
        # Active ROI should be significantly narrower than full 600px width
        self.assertGreater(x0, 140)
        self.assertLess(x1, 460)
        self.assertEqual(cm.w1.shape, (y1 - y0, x1 - x0))
        self.assertEqual(cm.w2.shape, (y1 - y0, x1 - x0))

    def test_three_clone_sofa_composite_matches_ground_truth(self):
        w, h = 480, 270
        bg = _make_textured_sofa_bg(w, h)

        # Take 1 (Left), Take 2 (Center), Take 3 (Right)
        take_left = bg.copy()
        cv2.circle(take_left, (90, 175), 34, (40, 70, 210), -1)  # Left clone + book
        take_center = bg.copy()
        cv2.circle(take_center, (240, 175), 34, (40, 190, 70), -1)  # Center clone
        take_right = bg.copy()
        cv2.circle(take_right, (390, 175), 34, (210, 110, 40), -1)  # Right clone

        # Ground truth with all 3 clones present simultaneously
        gt = bg.copy()
        cv2.circle(gt, (90, 175), 34, (40, 70, 210), -1)
        cv2.circle(gt, (240, 175), 34, (40, 190, 70), -1)
        cv2.circle(gt, (390, 175), 34, (210, 110, 40), -1)

        m_center = CompiledLayerMask(w, h, {"preset": "center_third", "feather_px": 16})
        m_right = CompiledLayerMask(w, h, {"preset": "right_third", "feather_px": 16})

        comp = take_left.copy()
        m_center.composite_onto(comp, take_center)
        m_right.composite_onto(comp, take_right)

        mae = float(np.mean(np.abs(comp.astype(np.float32) - gt.astype(np.float32))))
        self.assertLess(mae, 0.5, f"3x clone composite diverged from ground truth (MAE={mae:.3f})")

    def test_tripod_auto_align_recovers_shift(self):
        w, h = 480, 270
        base = _make_textured_sofa_bg(w, h)
        # Simulate a 3.0px horizontal, -2.0px vertical tripod bump on layer 2
        M_bump = np.array([[1.0, 0.0, -3.0], [0.0, 1.0, 2.0]], dtype=np.float32)
        bumped = cv2.warpAffine(base, M_bump, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

        M_est = estimate_tripod_alignment(base, bumped)
        self.assertIsNotNone(M_est)
        # Should recover approximately (+3.0, -2.0)
        self.assertAlmostEqual(float(M_est[0, 2]), 3.0, delta=0.6)
        self.assertAlmostEqual(float(M_est[1, 2]), -2.0, delta=0.6)

    def test_seam_exposure_match_reduces_drift(self):
        w, h = 480, 270
        base = _make_textured_sofa_bg(w, h)
        drifted = np.clip(base.astype(np.int16) + 16, 0, 255).astype(np.uint8)
        alpha = build_alpha_mask(w, h, {"preset": "right_half", "feather_px": 24})

        lut = estimate_seam_exposure_lut(base, drifted, alpha)
        self.assertIsNotNone(lut)
        corrected = cv2.LUT(drifted, lut)

        seam = (alpha > 0.1) & (alpha < 0.9)
        err_before = float(np.mean(np.abs(base[seam].astype(np.float32) - drifted[seam].astype(np.float32))))
        err_after = float(np.mean(np.abs(base[seam].astype(np.float32) - corrected[seam].astype(np.float32))))
        self.assertLess(err_after, err_before * 0.25, f"Exposure match did not reduce seam drift ({err_before:.2f} -> {err_after:.2f})")

    def test_seam_overlay_and_cache_tag(self):
        w, h = 320, 180
        img = _make_textured_sofa_bg(w, h)
        cm = CompiledLayerMask(w, h, "center_third")
        vis = cm.draw_seam_overlay(img, layer_index=1)
        self.assertEqual(vis.shape, img.shape)
        self.assertNotEqual(layers_cache_tag([{"mask": "center_third"}]), layers_cache_tag([{"mask": "right_third"}]))

    def test_ai_subject_config_and_tv_range_opacity_solidification(self):
        cfg = parse_mask_config("ai_subject")
        self.assertEqual(cfg["type"], "ai_subject")
        with self.assertRaises(ValueError):
            build_alpha_mask(160, 90, "ai_subject")

        # Bright red background + dark black foreground pants with TV-range (235) matte
        w, h = 240, 160
        bg = np.full((h, w, 3), (20, 30, 240), dtype=np.uint8)
        fg = np.full((h, w, 3), (12, 12, 12), dtype=np.uint8)
        matte = np.zeros((h, w), dtype=np.uint8)
        matte[30:130, 70:170] = 235  # MPEG-4 TV-range max white

        cm = CompiledLayerMask(w, h, {"type": "ai_subject", "feather_px": 2, "erode_px": 0})
        comp = bg.copy()
        cm.composite_onto(comp, fg, matte_u8=matte)

        # Deep interior of dark pants must be 100.0% opaque (zero red background bleed-through)
        center_px = comp[80, 120]
        self.assertEqual(tuple(int(v) for v in center_px), (12, 12, 12))
        # Outside matte must remain pure background
        self.assertEqual(tuple(int(v) for v in comp[10, 10]), (20, 30, 240))

    def test_ai_subject_shadow_and_fg_gain(self):
        w, h = 240, 160
        bg = np.full((h, w, 3), 180, dtype=np.uint8)
        fg = np.full((h, w, 3), 100, dtype=np.uint8)
        matte = np.zeros((h, w), dtype=np.uint8)
        matte[40:120, 60:110] = 255

        cm = CompiledLayerMask(
            w,
            h,
            {
                "type": "ai_subject",
                "feather_px": 1,
                "shadow_opacity": 0.45,
                "shadow_offset_px": [20, 0],
                "shadow_blur_px": 8,
                "fg_gain": 1.10,
            },
        )
        comp = bg.copy()
        cm.composite_onto(comp, fg, matte_u8=matte)

        # Foreground lifted ~10% (100 -> 110)
        self.assertGreaterEqual(int(comp[80, 85, 0]), 108)
        # Background directly right of subject (shadow zone x=122) darkened below 180
        self.assertLess(int(comp[80, 122, 0]), 150)
        # Far-left background untouched
        self.assertEqual(int(comp[80, 10, 0]), 180)

    def test_transparent_png_banner_overlay_preserves_alpha(self):
        import tempfile
        from PIL import Image
        from transitions_and_fx import build_image_overlay_plate

        with tempfile.TemporaryDirectory() as td:
            png_path = os.path.join(td, "tilted_banner.png")
            im = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
            for y in range(25, 75):
                for x in range(40, 160):
                    im.putpixel((x, y), (20, 77, 46, 255))
            im.save(png_path)

            plate = build_image_overlay_plate(640, 360, png_path, y_pct=30.0, width_pct=50.0, corner_radius=0)
            self.assertIsNotNone(plate)
            bgr, alpha = plate
            # Outer corner of banner bounding box must remain transparent (not filled solid!)
            self.assertLess(float(alpha[10, 10]), 0.01)
            # Center of green rectangle must be opaque
            self.assertGreater(float(alpha[int(360 * 0.30), 320]), 0.95)

    def test_alexandra_cover_generator_smoke(self):
        import tempfile
        tools_dir = os.path.join(REPO_ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from generate_alexandra_cover import generate_cover

        with tempfile.TemporaryDirectory() as td:
            src_jpg = os.path.join(td, "src.jpg")
            out_jpg = os.path.join(td, "cover.jpg")
            cv2.imwrite(src_jpg, np.full((1920, 1080, 3), 120, dtype=np.uint8))
            generate_cover(
                input_path=src_jpg,
                output_path=out_jpg,
                top_text="Cărțile mele neterminate",
                bottom_lines=["în timp ce mă văd că", "încep o lectură nouă"],
                center_y_pct=24.0,
                top_angle_deg=3.0,
            )
            self.assertTrue(os.path.exists(out_jpg))
            cov = cv2.imread(out_jpg)
            self.assertEqual(cov.shape, (1920, 1080, 3))

    def test_layer_delay_ping_pong_and_matte_path_render(self):
        import json
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            src_mp4 = os.path.join(td, "base.mp4")
            matte_mp4 = os.path.join(td, "matte.mp4")
            tl_json = os.path.join(td, "tl.json")
            out_mp4 = os.path.join(td, "out.mp4")

            w, h, fps = 320, 180, 25
            wr_s = cv2.VideoWriter(src_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), True)
            wr_m = cv2.VideoWriter(matte_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), True)
            for i in range(25):
                frm = np.full((h, w, 3), (40 + i * 4, 90, 140), dtype=np.uint8)
                wr_s.write(frm)
                m = np.zeros((h, w, 3), dtype=np.uint8)
                if i >= 8:
                    m[40:140, 100:220] = 255
                wr_m.write(m)
            wr_s.release()
            wr_m.release()

            tl = {
                "resolution": "source",
                "fps": 25,
                "export_quality": "instagram_max",
                "loudnorm": False,
                "clips": [
                    {
                        "path": src_mp4,
                        "start_sec": 0.0,
                        "duration_sec": 1.0,
                        "mute": True,
                        "layers": [
                            {
                                "path": src_mp4,
                                "start_sec": 0.0,
                                "duration_sec": 0.4,
                                "delay_sec": 0.2,
                                "hold_first_frame": True,
                                "hold_last_frame": True,
                                "hold_last_mode": "ping_pong",
                                "ping_pong_tail_sec": 0.2,
                                "ping_pong_slow": 2,
                                "mask": "left_half",
                                "mute": True,
                            },
                            {
                                "path": src_mp4,
                                "start_sec": 0.0,
                                "duration_sec": 1.0,
                                "matte_path": matte_mp4,
                                "mask": {"type": "ai_subject", "shadow_opacity": 0.3, "fg_gain": 1.05},
                                "mute": True,
                            },
                        ],
                    }
                ],
            }
            with open(tl_json, "w", encoding="utf-8") as f:
                json.dump(tl, f)

            cli = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
            res = subprocess.run(
                [sys.executable, cli, "render", "--timeline", tl_json, "--output", out_mp4],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"CLI render failed:\n{res.stderr}\n{res.stdout}")
            self.assertTrue(os.path.exists(out_mp4))
            cap = cv2.VideoCapture(out_mp4)
            n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertGreaterEqual(n_out, 22)


if __name__ == "__main__":
    unittest.main()
