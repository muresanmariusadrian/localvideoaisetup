import os
import re
import json
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
import imageio_ffmpeg

register_heif_opener()

PHOTO_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".webm", ".m4v", ".avi", ".mts"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}

RESOLUTION_PRESETS = {
    "9:16": (1080, 1920),
    "9:16_4k": (2160, 3840),
    "9:16_preview": (540, 960),
    "16:9": (1920, 1080),
    "16:9_4k": (3840, 2160),
    "16:9_preview": (960, 540),
    "4k": (3840, 2160),
    "1080p": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

_FACE_CASCADE = None


def get_ffmpeg_exe():
    return imageio_ffmpeg.get_ffmpeg_exe()


def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(xml_path):
                _FACE_CASCADE = cv2.CascadeClassifier(xml_path)
        except Exception:
            _FACE_CASCADE = False
    return _FACE_CASCADE if _FACE_CASCADE is not False else None


def detect_subject_focus_xy(img_bgr):
    """Detects the primary subject's focal point [fx, fy] (normalized 0.0..1.0) and bounding box.
    Uses a two-tier pipeline:
    1. OpenCV Haar Frontal Face detector (for fast portrait head anchoring)
    2. DirectML U2Net subject mask upper-torso/head centroid fallback
    Returns (focus_xy, bbox_norm)."""
    h, w = img_bgr.shape[:2]
    scale = 480.0 / max(h, w, 1)
    sw, sh = max(int(round(w * scale)), 64), max(int(round(h * scale)), 64)
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    # Tier 1: Fast DirectML U2Net subject mask if available
    try:
        from transitions_and_fx import segment_subject_low_power
        mask = segment_subject_low_power(small)
        ys, xs = np.where(mask > 110)
        if len(ys) > (sw * sh * 0.01):
            x0, x1 = float(np.min(xs)) / sw, float(np.max(xs)) / sw
            y0, y1 = float(np.min(ys)) / sh, float(np.max(ys)) / sh
            # Bias focal point toward the upper 35% of the subject mask so heads are protected
            upper_cut = np.min(ys) + 0.38 * (np.max(ys) - np.min(ys))
            upper_mask = ys <= upper_cut
            fx = float(np.mean(xs[upper_mask])) / sw if np.any(upper_mask) else float(np.mean(xs)) / sw
            fy = float(np.min(ys) + 0.35 * (np.max(ys) - np.min(ys))) / sh
            return [round(float(np.clip(fx, 0.15, 0.85)), 3), round(float(np.clip(fy, 0.15, 0.85)), 3)], [
                round(x0, 3),
                round(y0, 3),
                round(x1, 3),
                round(y1, 3),
            ]
    except Exception:
        pass

    # Tier 2: OpenCV Face Cascade fallback
    cascade = _get_face_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(28, 28))
        if len(faces) > 0:
            # Pick largest face
            fx_b, fy_b, fw_b, fh_b = max(faces, key=lambda b: b[2] * b[3])
            cx = (fx_b + fw_b * 0.5) / float(sw)
            cy = (fy_b + fh_b * 0.65) / float(sh)
            return [round(float(np.clip(cx, 0.15, 0.85)), 3), round(float(np.clip(cy, 0.15, 0.85)), 3)], [
                round(fx_b / float(sw), 3),
                round(fy_b / float(sh), 3),
                round((fx_b + fw_b) / float(sw), 3),
                round((fy_b + fh_b) / float(sh), 3),
            ]

    return [0.5, 0.42], [0.2, 0.15, 0.8, 0.85]


def load_photo_bgr(path):
    """Loads any photo (.HEIC, .JPG, .PNG, .WEBP) with EXIF orientation applied and returns BGR uint8 array."""
    pil_im = Image.open(path)
    pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
    rgb = np.array(pil_im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def inspect_media(path, detect_focus=True):
    """Inspects any photo or video from iPhone 15/17, OnePlus 13, Android, or camera.
    Returns structured metadata dictionary including auto-detected subject focus coordinates."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Media file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    info = {
        "path": os.path.abspath(path),
        "filename": os.path.basename(path),
        "extension": ext,
        "size_bytes": os.path.getsize(path),
    }

    if ext in PHOTO_EXTS:
        info["media_type"] = "photo"
        im = Image.open(path)
        exif_im = ImageOps.exif_transpose(im)
        w, h = exif_im.size
        info["width"] = w
        info["height"] = h
        info["aspect_ratio"] = round(w / max(h, 1), 4)
        info["orientation"] = "vertical" if h > w else ("horizontal" if w > h else "square")
        info["mode"] = exif_im.mode
        if detect_focus:
            rgb = np.array(exif_im.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            focus_xy, bbox = detect_subject_focus_xy(bgr)
            info["auto_focus_xy"] = focus_xy
            info["subject_bbox_norm"] = bbox
        return info

    # Otherwise inspect video via ffmpeg -i stderr
    info["media_type"] = "video"
    ffmpeg_exe = get_ffmpeg_exe()
    res = subprocess.run([ffmpeg_exe, "-i", path], capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = res.stderr

    # Duration
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", stderr)
    if m_dur:
        hrs, mins, secs = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        info["duration_sec"] = round(hrs * 3600 + mins * 60 + secs, 3)
    else:
        info["duration_sec"] = 0.0

    # Video stream details
    m_vid = re.search(r"Stream #\d+:\d+.*Video:\s*([^\n]+)", stderr)
    v_line = m_vid.group(1) if m_vid else ""
    info["raw_video_stream"] = v_line.strip()

    m_res = re.search(r"(\d{3,5})x(\d{3,5})", v_line)
    w = int(m_res.group(1)) if m_res else 1920
    h = int(m_res.group(2)) if m_res else 1080

    # Check displaymatrix rotation (common on iPhone and OnePlus vertical videos)
    m_rot = re.search(r"rotation of (-?\d+\.\d+) degrees", stderr)
    rot_deg = float(m_rot.group(1)) if m_rot else 0.0
    if abs(rot_deg) in (90.0, 270.0):
        w, h = h, w
    info["rotation_degrees"] = rot_deg
    info["width"] = w
    info["height"] = h
    info["aspect_ratio"] = round(w / max(h, 1), 4)
    info["orientation"] = "vertical" if h > w else ("horizontal" if w > h else "square")

    # FPS
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", v_line)
    info["fps"] = float(m_fps.group(1)) if m_fps else 30.0

    # HDR detection (iPhone Dolby Vision / HLG arib-std-b67, OnePlus HDR10 smpte2084 / bt2020)
    is_hdr = any(
        k in v_line.lower() or k in stderr.lower()
        for k in ["arib-std-b67", "smpte2084", "bt2020", "dolby vision", "dvhe", "p010", "yuv420p10"]
    )
    info["is_hdr"] = is_hdr
    info["has_audio"] = bool(re.search(r"Stream #\d+:\d+.*Audio:", stderr))

    if detect_focus:
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            focus_xy, bbox = detect_subject_focus_xy(frame)
            info["auto_focus_xy"] = focus_xy
            info["subject_bbox_norm"] = bbox
        else:
            info["auto_focus_xy"] = [0.5, 0.42]
    return info


def smart_frame_image(img_bgr, target_w, target_h, fit_mode="smart_crop", focus_xy=None):
    """Frames an arbitrary aspect-ratio image into (target_w, target_h):
    - 'smart_crop': crops to fill target_w x target_h centered on focus_xy (or auto-detected subject focus).
    - 'blur_pad': preserves full image inside frame over a soft frosted-glass blurred background (CapCut style).
    - 'editorial_card': places clean framed media onto warm alabaster canvas (#F7F5F0) matching @alexandra.maria.muresan feed aesthetic.
    - 'contain': letterboxes over clean black."""
    h, w = img_bgr.shape[:2]
    if (w, h) == (target_w, target_h) and fit_mode == "smart_crop" and (focus_xy is None or focus_xy == "auto"):
        return img_bgr.copy()

    if fit_mode == "editorial_card":
        # Warm alabaster paper canvas (#F7F5F0 -> BGR 240, 245, 247)
        canvas = np.full((target_h, target_w, 3), (240, 245, 247), dtype=np.uint8)
        inner_w = int(round(target_w * 0.86))
        inner_h = int(round(target_h * 0.68))
        scale = min(inner_w / float(w), inner_h / float(h))
        nw, nh = max(int(round(w * scale)), 2), max(int(round(h * scale)), 2)
        fg = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        x0 = (target_w - nw) // 2
        y0 = max(int(round(target_h * 0.11)), (target_h - nh) // 2 - int(round(target_h * 0.05)))
        y0 = min(y0, max(target_h - nh - 20, 0))
        canvas[y0:y0 + nh, x0:x0 + nw] = fg
        cv2.rectangle(canvas, (x0, y0), (x0 + nw - 1, y0 + nh - 1), (202, 212, 224), 2)
        return canvas

    if fit_mode == "blur_pad":
        bg = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        bg = cv2.GaussianBlur(bg, (99, 99), 0)
        bg = (bg.astype(np.float32) * 0.65).astype(np.uint8)
        scale = min(target_w / float(w), target_h / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        fg = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        x0 = (target_w - nw) // 2
        y0 = (target_h - nh) // 2
        bg[y0:y0 + nh, x0:x0 + nw] = fg
        return bg

    if fit_mode == "contain":
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        scale = min(target_w / float(w), target_h / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        fg = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        x0 = (target_w - nw) // 2
        y0 = (target_h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = fg
        return canvas

    # Default: 'smart_crop' (fills entire frame while keeping subject head/torso centered)
    scale = max(target_w / float(w), target_h / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    if focus_xy is not None and focus_xy != "auto" and len(focus_xy) == 2:
        fx, fy = float(focus_xy[0]), float(focus_xy[1])
    else:
        auto_fxy, _ = detect_subject_focus_xy(img_bgr)
        fx, fy = auto_fxy[0], auto_fxy[1]

    cx = int(fx * nw)
    cy = int(fy * nh)
    x0 = int(np.clip(cx - target_w // 2, 0, max(nw - target_w, 0)))
    y0 = int(np.clip(cy - target_h // 2, 0, max(nh - target_h, 0)))
    return resized[y0:y0 + target_h, x0:x0 + target_w].copy()


def normalize_video_clip(
    input_path,
    output_path,
    target_w,
    target_h,
    target_fps=30,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    fit_mode="smart_crop",
    focus_xy=None,
    encoder="h264_amf",
    crop_scale=1.0,
):
    """Normalizes any video clip (iPhone 15/17 .MOV HDR/Dolby Vision, OnePlus 13 .MP4 4K/60/120fps VFR)
    to constant-framerate (CFR) Rec.709 SDR at (target_w, target_h) and target_fps, honoring focus_xy."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if os.path.exists(output_path) and os.path.getsize(output_path) > 4096:
        return output_path

    meta = inspect_media(input_path, detect_focus=(focus_xy is None or focus_xy == "auto"))
    ffmpeg_exe = get_ffmpeg_exe()

    vf_parts = []
    # 1. Speed adjustment if requested
    if abs(speed_factor - 1.0) > 0.01:
        pts_mult = 1.0 / max(speed_factor, 0.05)
        vf_parts.append(f"setpts={pts_mult:.4f}*PTS")

    # 2. Constant framerate (fixes Android/OnePlus VFR & matches project timeline FPS)
    vf_parts.append(f"fps={target_fps}")

    # 3. Aspect ratio scaling & framing with focus_xy support
    if fit_mode == "blur_pad":
        vf_parts.append(
            f"split[bg][fg];"
            f"[bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},gblur=sigma=35,eq=brightness=-0.12[bg_out];"
            f"[fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2"
        )
    elif fit_mode == "editorial_card":
        inner_w = (int(round(target_w * 0.86)) // 2) * 2
        inner_h = (int(round(target_h * 0.68)) // 2) * 2
        y_top = int(round(target_h * 0.11))
        vf_parts.append(
            f"scale={inner_w}:{inner_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:{y_top}:color=#F7F5F0"
        )
    elif fit_mode == "contain":
        vf_parts.append(
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        if focus_xy is not None and focus_xy != "auto" and len(focus_xy) == 2:
            fx, fy = float(focus_xy[0]), float(focus_xy[1])
        else:
            fxy = meta.get("auto_focus_xy", [0.5, 0.42])
            fx, fy = float(fxy[0]), float(fxy[1])
        fx = np.clip(fx, 0.0, 1.0)
        fy = np.clip(fy, 0.0, 1.0)
        c_sc = float(np.clip(float(crop_scale or 1.0), 1.0, 2.2))
        if c_sc > 1.002:
            # True 4K lossless crop FIRST centered on focus_xy, then single Lanczos downscale to target_w x target_h
            inv = 1.0 / c_sc
            vf_parts.append(
                f"crop=trunc(iw*{inv:.6f}/2)*2:trunc(ih*{inv:.6f}/2)*2:"
                f"clip(iw*{fx:.4f}-iw*{inv*0.5:.6f}\\,0\\,iw-trunc(iw*{inv:.6f}/2)*2):"
                f"clip(ih*{fy:.4f}-ih*{inv*0.5:.6f}\\,0\\,ih-trunc(ih*{inv:.6f}/2)*2),"
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={target_w}:{target_h}:clip((iw-{target_w})*{fx:.3f}\\,0\\,iw-{target_w}):clip((ih-{target_h})*{fy:.3f}\\,0\\,ih-{target_h})"
            )
        else:
            vf_parts.append(
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={target_w}:{target_h}:clip((iw-{target_w})*{fx:.3f}\\,0\\,iw-{target_w}):clip((ih-{target_h})*{fy:.3f}\\,0\\,ih-{target_h})"
            )

    # 4. HDR (iPhone Dolby Vision / HLG / HDR10) -> Rec.709 SDR highlight-safe normalization
    if meta.get("is_hdr"):
        vf_parts.append("curves=master='0/0 0.72/0.76 1/0.96',eq=saturation=1.05:contrast=1.03")
    vf_parts.append("format=yuv420p")

    vf_str = ",".join(vf_parts)

    def _build_cmd(enc):
        c = [ffmpeg_exe, "-y"]
        if start_sec > 0:
            c += ["-ss", f"{start_sec:.3f}"]
        c += ["-i", input_path]
        if duration_sec is not None and duration_sec > 0:
            c += ["-t", f"{duration_sec:.3f}"]
        c += ["-vf", vf_str]
        if enc == "h264_amf":
            c += [
                "-c:v", "h264_amf",
                "-quality", "quality",
                "-rc", "cqp",
                "-qp_i", "13",
                "-qp_p", "13",
                "-pix_fmt", "yuv420p",
            ]
        else:
            c += [
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "11",
                "-pix_fmt", "yuv420p",
            ]
        if meta.get("has_audio") and 0.5 <= speed_factor <= 2.0:
            if abs(speed_factor - 1.0) > 0.01:
                c += ["-af", f"atempo={speed_factor:.4f}"]
            c += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        else:
            c += ["-an"]
        c.append(output_path)
        return c

    try:
        subprocess.run(_build_cmd(encoder), check=True, capture_output=True)
    except subprocess.CalledProcessError:
        if encoder == "h264_amf":
            subprocess.run(_build_cmd("libx264"), check=True, capture_output=True)
        else:
            raise
    return output_path


def ingest_from_downloads(downloads_dir=None, inputs_dir=r"D:\VideoAIEditingLocal\inputs", max_age_hours=72.0):
    """Scans the user's Downloads folder for recent Google Photos archives (Photos-*.zip)
    or direct iPhone/Android media files (.MOV, .MP4, .HEIC, .JPG) and imports them into inputs_dir."""
    import time
    import shutil
    import zipfile

    if not downloads_dir:
        downloads_dir = os.path.join(os.path.expanduser("~"), "Downloads")
    os.makedirs(inputs_dir, exist_ok=True)

    if not os.path.exists(downloads_dir):
        return {"imported_count": 0, "files": [], "note": f"Downloads folder not found: {downloads_dir}"}

    cutoff = time.time() - (float(max_age_hours) * 3600.0)
    imported = []

    for fname in sorted(os.listdir(downloads_dir)):
        fpath = os.path.join(downloads_dir, fname)
        if not os.path.isfile(fpath):
            continue
        mtime = os.path.getmtime(fpath)
        if mtime < cutoff:
            continue

        ext = os.path.splitext(fname)[1].lower()
        # Unpack Google Photos zip archives (e.g., Photos-001.zip, GooglePhotos.zip)
        if ext == ".zip" and ("photo" in fname.lower() or "iphone" in fname.lower() or "video" in fname.lower()):
            try:
                with zipfile.ZipFile(fpath, "r") as zf:
                    for member in zf.namelist():
                        m_ext = os.path.splitext(member)[1].lower()
                        if m_ext in PHOTO_EXTS or m_ext in VIDEO_EXTS:
                            base_name = os.path.basename(member)
                            if not base_name:
                                continue
                            dest = os.path.join(inputs_dir, base_name)
                            if not os.path.exists(dest):
                                with zf.open(member) as src_f, open(dest, "wb") as dst_f:
                                    shutil.copyfileobj(src_f, dst_f)
                                imported.append(dest)
            except Exception:
                pass
        elif ext in PHOTO_EXTS or ext in VIDEO_EXTS:
            dest = os.path.join(inputs_dir, fname)
            if not os.path.exists(dest):
                shutil.copy2(fpath, dest)
                imported.append(dest)

    return {
        "imported_count": len(imported),
        "inputs_dir": os.path.abspath(inputs_dir),
        "files": [os.path.abspath(p) for p in imported],
    }
