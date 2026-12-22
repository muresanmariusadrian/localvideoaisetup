"""
Reusable Instagram Reels Cover Photo Generator — Alexandra Brand Template
Pattern (matched to @alexandra.maria.muresan feed):
  - Top banner: Solid Black (#0E0E0E) rectangle tilted +3.0 deg, crisp white Segoe UI text
  - Bottom banner: Deep Forest Green (#144D2E) rectangle, 1-2 lines crisp white Segoe UI text
  - Positioned in the Instagram 3:4 / 4:5 profile-grid safe zone (lower third, ~73% Y)
"""
import argparse
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageOps

_SCRIPTS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from studio_platform import resolve_ffmpeg_exe, get_studio_font_candidates


def _load_font(size_px, bold=False):
    for fp in get_studio_font_candidates(bold=bold, family="sans"):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_banner_patch(lines, font, bg_rgba, text_rgba, pad_x, pad_y, line_gap, angle_deg=0.0):
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d_tmp = ImageDraw.Draw(tmp)
    metrics = []
    max_w = 0
    total_h = 0
    for ln in lines:
        bb = d_tmp.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        metrics.append((ln, lw, lh, bb[0], bb[1]))
        max_w = max(max_w, lw)
        total_h += lh
    total_h += line_gap * max(len(lines) - 1, 0)

    box_w = max_w + pad_x * 2
    box_h = total_h + pad_y * 2
    patch = Image.new("RGBA", (box_w, box_h), bg_rgba)
    draw = ImageDraw.Draw(patch)
    cy = pad_y
    for ln, lw, lh, x0_b, y0_b in metrics:
        tx = (box_w - lw) // 2 - x0_b
        ty = cy - y0_b
        draw.text((tx, ty), ln, font=font, fill=text_rgba)
        cy += lh + line_gap

    if abs(angle_deg) > 0.05:
        patch = patch.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return patch


def generate_cover(
    input_path,
    output_path,
    top_text,
    bottom_lines,
    timestamp_sec=None,
    center_y_pct=74.0,
    top_angle_deg=3.0,
    bottom_angle_deg=0.0,
    enhance=None,
):
    tmp_frame = None
    ext = os.path.splitext(input_path)[1].lower()
    is_video = ext in (".mp4", ".mov", ".mkv")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if is_video:
            if timestamp_sec is None:
                timestamp_sec = 0.0
            tmp_frame = output_path + ".raw_frame.jpg"
            ff = resolve_ffmpeg_exe()
            subprocess.run(
                [ff, "-y", "-ss", f"{float(timestamp_sec):.3f}", "-i", input_path, "-frames:v", "1", "-q:v", "1", tmp_frame],
                check=True,
                capture_output=True,
            )
            with Image.open(tmp_frame) as im:
                img = im.convert("RGBA")
        else:
            with Image.open(input_path) as im:
                img = ImageOps.exif_transpose(im).convert("RGBA")

        # Only apply subtle studio enhance on raw photo inputs by default (avoid double-grading already-graded MP4s)
        do_enhance = (not is_video) if enhance is None else bool(enhance)
        if do_enhance:
            rgb = img.convert("RGB")
            rgb = ImageEnhance.Brightness(rgb).enhance(1.03)
            rgb = ImageEnhance.Contrast(rgb).enhance(1.06)
            rgb = ImageEnhance.Color(rgb).enhance(1.03)
            rgb = ImageEnhance.Sharpness(rgb).enhance(1.10)
            canvas = rgb.convert("RGBA")
        else:
            canvas = img

        w, h = canvas.size
        scale = min(w, h) / 1080.0

        font_top = _load_font(int(round(62 * scale)), bold=False)
        font_bot = _load_font(int(round(58 * scale)), bold=False)

        pad_x_top = int(round(38 * scale))
        pad_y_top = int(round(20 * scale))
        pad_x_bot = int(round(42 * scale))
        pad_y_bot = int(round(22 * scale))
        line_gap_bot = int(round(14 * scale))

        # Pillow rotate() positive angle = counter-clockwise (matches slight upward-right tilt)
        top_patch = _render_banner_patch(
            [top_text],
            font=font_top,
            bg_rgba=(14, 14, 14, 255),
            text_rgba=(255, 255, 255, 255),
            pad_x=pad_x_top,
            pad_y=pad_y_top,
            line_gap=0,
            angle_deg=top_angle_deg,
        )
        bot_patch = _render_banner_patch(
            bottom_lines,
            font=font_bot,
            bg_rgba=(20, 77, 46, 255),  # Deep Forest Green #144D2E
            text_rgba=(255, 255, 255, 255),
            pad_x=pad_x_bot,
            pad_y=pad_y_bot,
            line_gap=line_gap_bot,
            angle_deg=bottom_angle_deg,
        )

        max_patch_w = max(64, int(round(w * 0.96)))
        if top_patch.width > max_patch_w:
            r = max_patch_w / float(top_patch.width)
            top_patch = top_patch.resize((max_patch_w, max(16, int(round(top_patch.height * r)))), Image.Resampling.LANCZOS)
        if bot_patch.width > max_patch_w:
            r = max_patch_w / float(bot_patch.width)
            bot_patch = bot_patch.resize((max_patch_w, max(16, int(round(bot_patch.height * r)))), Image.Resampling.LANCZOS)

        overlap_px = int(round(16 * scale))
        total_block_h = top_patch.height + bot_patch.height - overlap_px
        block_y0 = int(round(h * (center_y_pct / 100.0))) - total_block_h // 2
        block_y0 = max(0, min(max(0, h - total_block_h), block_y0))

        # Paste green bottom banner first, then black tilted top banner slightly overlapping on top
        bot_x = max(0, (w - bot_patch.width) // 2)
        bot_y = max(0, min(max(0, h - bot_patch.height), block_y0 + top_patch.height - overlap_px))
        canvas.alpha_composite(bot_patch, (bot_x, bot_y))

        top_x = max(0, (w - top_patch.width) // 2)
        top_y = max(0, min(max(0, h - top_patch.height), block_y0))
        canvas.alpha_composite(top_patch, (top_x, top_y))

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        canvas.convert("RGB").save(output_path, quality=96, subsampling=0)
        print(f"COVER_SAVED: {output_path} ({w}x{h})")
    finally:
        if tmp_frame and os.path.exists(tmp_frame):
            try:
                os.remove(tmp_frame)
            except OSError:
                pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--timestamp", type=float, default=None)
    ap.add_argument("--top-text", required=True)
    ap.add_argument("--bottom-lines", nargs="+", required=True)
    ap.add_argument("--y-pct", type=float, default=74.0)
    ap.add_argument("--top-angle", type=float, default=3.0)
    args = ap.parse_args()
    generate_cover(
        input_path=args.input,
        output_path=args.output,
        top_text=args.top_text,
        bottom_lines=args.bottom_lines,
        timestamp_sec=args.timestamp,
        center_y_pct=args.y_pct,
        top_angle_deg=args.top_angle,
    )
