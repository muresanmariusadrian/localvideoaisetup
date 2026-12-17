import json
import os
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from media_ingest import inspect_media
from transitions_and_fx import (
    BW_STYLES,
    PICTURE_LAYOUT_PRESETS,
    PRO_TRANSITION_TYPES,
    apply_bw_blend,
    apply_clip_bw_fade,
    apply_color_fades,
    build_image_overlay_plate,
    composite_pictures_on_frame,
    render_photo_clip_base_frame,
    render_transition_frames,
)


def _make_colorful_frame(h=320, w=180):
    """Creates a vivid colorful synthetic BGR frame so chroma saturation is unmistakable."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[: h // 3, :] = (30, 50, 230)          # Vivid red top
    frame[h // 3 : 2 * h // 3, :] = (40, 210, 45)  # Vivid green middle
    frame[2 * h // 3 :, :] = (230, 75, 35)      # Vivid blue bottom
    return frame


def _mean_chroma_spread(bgr):
    """Mean per-pixel max(B,G,R) - min(B,G,R): ~0 for pure grayscale, high for vivid color."""
    cmax = bgr.max(axis=2).astype(np.float32)
    cmin = bgr.min(axis=2).astype(np.float32)
    return float((cmax - cmin).mean())


def _write_synthetic_video(path, w=360, h=640, fps=25, duration_sec=2.0, color_bgr=(40, 175, 220)):
    """Writes a short valid H.264/mp4v synthetic video clip for end-to-end CLI render tests."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    n = int(round(fps * duration_sec))
    for i in range(n):
        frm = np.full((h, w, 3), color_bgr, dtype=np.uint8)
        # Moving colorful accent bar so frames have real motion & color
        y0 = int((i / max(n - 1, 1)) * (h - 90))
        frm[y0 : y0 + 80, 30 : w - 30] = (210, 60, 40)
        cv2.circle(frm, (w // 2, h // 2), 60, (60, 220, 90), -1)
        writer.write(frm)
    writer.release()


def _write_synthetic_photo(path, w=400, h=300, exif_orientation=None):
    """Writes a synthetic JPEG/PNG photo with optional EXIF Orientation tag."""
    im = Image.new("RGB", (w, h), (35, 110, 195))
    draw = ImageDraw.Draw(im)
    # Distinct red top stripe and yellow bottom-right box to verify orientation
    draw.rectangle([0, 0, w - 1, h // 3], fill=(220, 45, 55))
    draw.rectangle([w // 2, h // 2, w - 20, h - 20], fill=(245, 210, 45))
    if exif_orientation is not None:
        exif = im.getexif()
        exif[0x0112] = int(exif_orientation)
        im.save(path, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        im.save(path)


class TestBWColorFade(unittest.TestCase):
    def test_bw_blend_styles_and_monotonic_desaturation(self):
        src = _make_colorful_frame()
        src_chroma = _mean_chroma_spread(src)
        self.assertGreater(src_chroma, 150.0)

        out0 = apply_bw_blend(src, 0.0)
        np.testing.assert_array_equal(out0, src)

        out_half = apply_bw_blend(src, 0.5, bw_style="neutral")
        out_full = apply_bw_blend(src, 1.0, bw_style="neutral")
        self.assertLess(_mean_chroma_spread(out_half), src_chroma * 0.6)
        self.assertLess(_mean_chroma_spread(out_full), 0.5)

        for style in BW_STYLES:
            out_s = apply_bw_blend(src, 1.0, bw_style=style, contrast=10.0, vignette=20.0)
            self.assertEqual(out_s.shape, src.shape)
            self.assertEqual(out_s.dtype, np.uint8)
            if style in ("cinema", "neutral", "noir"):
                self.assertLess(_mean_chroma_spread(out_s), 0.5, f"Style {style} should be neutral monochrome")
            else:
                # Silver / sepia have subtle warm tint (R > B)
                self.assertGreater(float(out_s[:, :, 2].mean()), float(out_s[:, :, 0].mean()))

    def test_color_fades_modes(self):
        src = _make_colorful_frame()
        # 1. to_bw_and_back (flashback pulse)
        fades = [
            {
                "start_sec": 1.0,
                "end_sec": 4.0,
                "mode": "to_bw_and_back",
                "fade_in_sec": 0.5,
                "fade_out_sec": 0.5,
                "bw_style": "cinema",
            }
        ]
        self.assertGreater(_mean_chroma_spread(apply_color_fades(src, 0.5, fades)), 150.0)
        mid_in = _mean_chroma_spread(apply_color_fades(src, 1.25, fades))
        peak = _mean_chroma_spread(apply_color_fades(src, 2.5, fades))
        mid_out = _mean_chroma_spread(apply_color_fades(src, 3.75, fades))
        after = _mean_chroma_spread(apply_color_fades(src, 4.5, fades))
        self.assertLess(peak, 0.5)
        self.assertGreater(mid_in, 20.0)
        self.assertLess(mid_in, 140.0)
        self.assertGreater(mid_out, 20.0)
        self.assertGreater(after, 150.0)

        # 2. color_to_bw with hold_after (omitted end_sec stays B&W) AND with explicit end_sec (also stays B&W unless hold_after=False)
        hold_fades = [{"start_sec": 2.0, "mode": "color_to_bw", "fade_in_sec": 0.5}]
        self.assertGreater(_mean_chroma_spread(apply_color_fades(src, 1.5, hold_fades)), 150.0)
        self.assertLess(_mean_chroma_spread(apply_color_fades(src, 5.0, hold_fades)), 0.5)

        hold_end_fades = [{"start_sec": 1.0, "end_sec": 2.0, "mode": "color_to_bw"}]
        self.assertLess(_mean_chroma_spread(apply_color_fades(src, 2.5, hold_end_fades)), 0.5)
        no_hold_fades = [{"start_sec": 1.0, "end_sec": 2.0, "mode": "color_to_bw", "hold_after": False}]
        self.assertGreater(_mean_chroma_spread(apply_color_fades(src, 2.5, no_hold_fades)), 150.0)

        # 3. bw_to_color (opens in B&W and blooms to color)
        bloom_fades = [{"start_sec": 0.0, "end_sec": 1.0, "mode": "bw_to_color"}]
        self.assertLess(_mean_chroma_spread(apply_color_fades(src, 0.0, bloom_fades)), 0.5)
        self.assertGreater(_mean_chroma_spread(apply_color_fades(src, 1.1, bloom_fades)), 150.0)

    def test_clip_bw_fade_shorthands(self):
        src = _make_colorful_frame()
        # to_bw: frame 0 color, last frame B&W
        f_start = apply_clip_bw_fade(src, 0, 50, 25, "to_bw")
        f_end = apply_clip_bw_fade(src, 49, 50, 25, "to_bw")
        self.assertGreater(_mean_chroma_spread(f_start), 150.0)
        self.assertLess(_mean_chroma_spread(f_end), 5.0)

        # from_bw: frame 0 B&W, last frame color
        f_start2 = apply_clip_bw_fade(src, 0, 50, 25, "from_bw")
        f_end2 = apply_clip_bw_fade(src, 49, 50, 25, "from_bw")
        self.assertLess(_mean_chroma_spread(f_start2), 0.5)
        self.assertGreater(_mean_chroma_spread(f_end2), 150.0)

    def test_bw_fade_transition_frames(self):
        self.assertIn("bw_fade", PRO_TRANSITION_TYPES)
        a = [_make_colorful_frame() for _ in range(15)]
        b = [np.full((320, 180, 3), (220, 180, 40), dtype=np.uint8) for _ in range(15)]
        out = render_transition_frames(a, b, trans_type="bw_fade")
        self.assertEqual(len(out), 15)
        # Midpoint should be cinema monochrome; edges retain color
        self.assertLess(_mean_chroma_spread(out[7]), 0.5)
        self.assertGreater(_mean_chroma_spread(out[0]), 60.0)
        self.assertGreater(_mean_chroma_spread(out[-1]), 60.0)


class TestRobustPictures(unittest.TestCase):
    def test_exif_transpose_and_max_height_clamping(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 400x300 landscape saved with EXIF Orientation=6 (90 deg CW -> 300x400 portrait)
            rot_path = os.path.join(tmpdir, "exif_rot.jpg")
            _write_synthetic_photo(rot_path, w=400, h=300, exif_orientation=6)

            meta = inspect_media(rot_path)
            self.assertEqual(meta["media_type"], "photo")
            self.assertEqual(meta["width"], 300)
            self.assertEqual(meta["height"], 400)
            self.assertEqual(meta["orientation"], "vertical")

            # Build plate with max_height_pct=30 on 1080x1920 -> card stays strictly bounded
            bgr, alpha = build_image_overlay_plate(
                540,
                960,
                rot_path,
                x_pct=73.0,
                y_pct=22.0,
                width_pct=70.0,
                max_height_pct=30.0,
                corner_radius=16,
                frame_style="border",
                border_px=4,
            )
            self.assertEqual(bgr.shape, (960, 540, 3))
            ys, xs = np.where(alpha > 0.5)
            self.assertGreater(len(ys), 100)
            # Right-aligned around x_pct=73
            self.assertGreater(float(xs.mean()), 540 * 0.55)
            # Height bounded by ~30% (+ border)
            self.assertLess(int(ys.max() - ys.min()), int(960 * 0.34))

    def test_layout_presets_polaroid_caption_and_dim_background(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "sample.png")
            _write_synthetic_photo(img_path, w=400, h=300)
            base = np.full((640, 360, 3), 180, dtype=np.uint8)

            for preset_name in ("top_card", "center_showcase", "pip_top_right", "polaroid", "split_top", "fullscreen"):
                self.assertIn(preset_name, PICTURE_LAYOUT_PRESETS)
                out = composite_pictures_on_frame(
                    base.copy(),
                    t_sec=2.0,
                    picture_items=[
                        {
                            "path": img_path,
                            "start_sec": 1.0,
                            "end_sec": 3.5,
                            "layout": preset_name,
                            "caption": "Test Caption",
                            "ken_burns": "in",
                        }
                    ],
                )
                self.assertEqual(out.shape, base.shape)
                self.assertGreater(float(np.abs(out.astype(np.int16) - base.astype(np.int16)).mean()), 2.0)

            # Verify dim_background darkens corners outside the picture card
            dim_out = composite_pictures_on_frame(
                base.copy(),
                t_sec=2.0,
                picture_items=[
                    {
                        "path": img_path,
                        "start_sec": 1.0,
                        "end_sec": 3.5,
                        "layout": "center_showcase",
                        "dim_background": 0.5,
                    }
                ],
            )
            self.assertLess(float(dim_out[5:25, 5:25].mean()), 120.0)

            # Edge case: full-width tilted card with long caption must not raise negative-dest error
            oversized = build_image_overlay_plate(
                360,
                640,
                img_path,
                x_pct=50.0,
                y_pct=50.0,
                width_pct=100.0,
                frame_style="polaroid",
                tilt_deg=10.0,
                caption="Un text foarte lung pentru polaroid care trebuie să încapă curat",
            )
            self.assertIsNotNone(oversized)
            self.assertEqual(oversized[0].shape, (640, 360, 3))

    def test_render_photo_clip_fit_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "photo.jpg")
            _write_synthetic_photo(img_path, w=600, h=400)
            for fm in ("smart_crop", "blur_pad", "contain"):
                frm = render_photo_clip_base_frame(img_path, 360, 640, fit_mode=fm)
                self.assertEqual(frm.shape, (640, 360, 3))
                self.assertEqual(frm.dtype, np.uint8)
                self.assertGreater(float(frm.mean()), 10.0)

    def test_end_to_end_render_bw_fade_pictures_and_photo_clip(self):
        """Full CLI render test combining video clip + photo cutaway clip + bw_fade transition
        + timed color_fades + pictures[] polaroid/PiP overlays + Romanian subtitle."""
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "clip1.mp4")
            pic1_path = os.path.join(tmpdir, "pic1.jpg")
            pic2_path = os.path.join(tmpdir, "pic2.jpg")
            _write_synthetic_video(vid_path, w=360, h=640, fps=25, duration_sec=2.0)
            _write_synthetic_photo(pic1_path, w=480, h=360)
            _write_synthetic_photo(pic2_path, w=400, h=500, exif_orientation=6)

            tl_path = os.path.join(tmpdir, "timeline.json")
            out_mp4 = os.path.join(tmpdir, "rendered.mp4")
            timeline = {
                "resolution": "360x640",
                "fps": 25,
                "bw_fade_in_sec": 0.5,
                "color_fades": [
                    {
                        "start_sec": 0.9,
                        "end_sec": 1.6,
                        "mode": "to_bw_and_back",
                        "fade_in_sec": 0.2,
                        "fade_out_sec": 0.2,
                        "bw_style": "cinema",
                    }
                ],
                "pictures": [
                    {
                        "path": pic1_path,
                        "start_sec": 0.3,
                        "end_sec": 1.4,
                        "layout": "polaroid",
                        "caption": "Amintire 2026",
                        "animation": "pop_in",
                        "ken_burns": "in",
                    },
                    {
                        "path": pic2_path,
                        "start_sec": 1.5,
                        "end_sec": 2.4,
                        "layout": "pip_top_right",
                        "animation": "slide_left",
                        "z_order": "below_subtitles",
                    },
                ],
                "subtitles": [
                    {"start_sec": 0.5, "end_sec": 2.5, "text": "Test subtitlu românesc"}
                ],
                "clips": [
                    {
                        "path": vid_path,
                        "duration_sec": 2.0,
                        "transition_to_next": {"type": "bw_fade", "duration_sec": 0.5},
                    },
                    {
                        "path": pic1_path,
                        "duration_sec": 1.5,
                        "fit_mode": "blur_pad",
                        "effect": "slow_zoom_in",
                        "bw_fade": "to_bw",
                    },
                ],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(timeline, f, indent=2)

            res = subprocess.run(
                [sys.executable, cli_script, "render", "--timeline", tl_path, "--output", out_mp4],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, f"Render failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
            self.assertTrue(os.path.exists(out_mp4))
            payload = json.loads(res.stdout)
            self.assertTrue(payload["validation"]["passed"], f"Validation failed: {payload['validation']}")
            self.assertEqual(payload["validation"]["metrics"]["black_frames_count"], 0)
            self.assertGreater(payload["validation"]["total_frames"], 60)


if __name__ == "__main__":
    unittest.main()
