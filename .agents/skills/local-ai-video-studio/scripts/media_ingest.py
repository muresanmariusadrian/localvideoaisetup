import os
import re
import subprocess
import numpy as np
import cv2
from studio_platform import resolve_ffmpeg_exe

VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".webm", ".m4v", ".avi", ".mts"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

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
    return resolve_ffmpeg_exe()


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
    """Detects the primary subject's face focal point [fx, fy] (normalized 0.0..1.0) and bounding box
    using OpenCV's fast Haar Frontal Face detector. Returns (focus_xy, bbox_norm)."""
    h, w = img_bgr.shape[:2]
    scale = 480.0 / max(h, w, 1)
    sw, sh = max(int(round(w * scale)), 64), max(int(round(h * scale)), 64)
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    cascade = _get_face_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(28, 28))
        if len(faces) > 0:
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


def inspect_media(path, detect_focus=True):
    """Inspects a video file (Sony a6700 4K 25p/50p S-Cinetone, phone .MOV/.MP4, etc.) via FFmpeg.
    Returns structured metadata dictionary including optional auto-detected face focus coordinates."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Media file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext in PHOTO_EXTS:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        return {
            "path": os.path.abspath(path),
            "filename": os.path.basename(path),
            "extension": ext,
            "size_bytes": os.path.getsize(path),
            "media_type": "photo",
            "duration_sec": 0.0,
            "rotation_degrees": 0.0,
            "width": int(w),
            "height": int(h),
            "aspect_ratio": round(w / max(h, 1), 4),
            "orientation": "vertical" if h > w else ("horizontal" if w > h else "square"),
            "fps": 25.0,
            "is_hdr": False,
            "has_audio": False,
            "auto_focus_xy": [0.5, 0.45],
        }
    if ext not in VIDEO_EXTS and ext not in AUDIO_EXTS:
        raise ValueError(f"Unsupported media file '{path}'. Supported: video, audio, or photo cutaway ({sorted(PHOTO_EXTS)}).")

    info = {
        "path": os.path.abspath(path),
        "filename": os.path.basename(path),
        "extension": ext,
        "size_bytes": os.path.getsize(path),
        "media_type": "video" if ext in VIDEO_EXTS else "audio",
    }

    ffmpeg_exe = get_ffmpeg_exe()
    res = subprocess.run([ffmpeg_exe, "-i", path], capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = res.stderr

    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", stderr)
    if m_dur:
        hrs, mins, secs = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        info["duration_sec"] = round(hrs * 3600 + mins * 60 + secs, 3)
    else:
        info["duration_sec"] = 0.0

    m_vid = re.search(r"Stream #\d+:\d+.*Video:\s*([^\n]+)", stderr)
    v_line = m_vid.group(1) if m_vid else ""
    info["raw_video_stream"] = v_line.strip()

    m_res = re.search(r"(\d{3,5})x(\d{3,5})", v_line)
    w = int(m_res.group(1)) if m_res else 1920
    h = int(m_res.group(2)) if m_res else 1080

    m_rot = re.search(r"rotation of (-?\d+\.\d+) degrees", stderr)
    rot_deg = float(m_rot.group(1)) if m_rot else 0.0
    if abs(rot_deg) in (90.0, 270.0):
        w, h = h, w
    info["rotation_degrees"] = rot_deg
    info["width"] = w
    info["height"] = h
    info["aspect_ratio"] = round(w / max(h, 1), 4)
    info["orientation"] = "vertical" if h > w else ("horizontal" if w > h else "square")

    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", v_line)
    info["fps"] = float(m_fps.group(1)) if m_fps else 25.0

    # HDR detection (strictly transfer/color-space tags so Sony 10-bit SDR S-Cinetone is never misclassified)
    is_hdr = any(
        k in v_line.lower() or k in stderr.lower()
        for k in ["arib-std-b67", "smpte2084", "bt2020", "dolby vision", "dvhe"]
    )
    info["is_hdr"] = is_hdr
    info["has_audio"] = bool(re.search(r"Stream #\d+:\d+.*Audio:", stderr))

    if detect_focus and info["media_type"] == "video":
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


def normalize_video_clip(
    input_path,
    output_path,
    target_w,
    target_h,
    target_fps=25,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    fit_mode="smart_crop",
    focus_xy=None,
    encoder="libx264",
    crop_scale=1.0,
    stabilize=None,
    motion_blur=None,
):
    """Normalizes a video clip to constant-framerate (CFR) Rec.709 SDR video-only intermediate
    at (target_w, target_h) and target_fps, honoring lossless 4K crop_scale, focus_xy,
    optional Cinema L1 Optimal-Path optical stabilization, and optional optical-flow motion blur."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if os.path.exists(output_path) and os.path.getsize(output_path) > 4096:
        return output_path

    mb_cfg = None
    if motion_blur:
        from motion_blur import parse_motion_blur_config
        mb_cfg = parse_motion_blur_config(motion_blur)

    stage_out = (output_path + ".pre_mb.mp4") if mb_cfg else output_path

    meta = inspect_media(input_path, detect_focus=(focus_xy is None or focus_xy == "auto"))

    if stabilize:
        from optical_stabilizer import parse_stabilize_config, stabilize_and_normalize_clip
        stab_cfg = parse_stabilize_config(stabilize)
        if stab_cfg and fit_mode == "smart_crop":
            stabilize_and_normalize_clip(
                input_path=input_path,
                output_path=stage_out,
                meta=meta,
                target_w=target_w,
                target_h=target_h,
                target_fps=target_fps,
                start_sec=start_sec,
                duration_sec=duration_sec,
                speed_factor=speed_factor,
                focus_xy=focus_xy,
                encoder=encoder,
                crop_scale=crop_scale,
                stabilize_cfg=stab_cfg,
            )
            if mb_cfg:
                from motion_blur import apply_motion_blur_to_video
                try:
                    apply_motion_blur_to_video(
                        input_path=stage_out,
                        output_path=output_path,
                        motion_blur_cfg=mb_cfg,
                        target_w=target_w,
                        target_h=target_h,
                        target_fps=target_fps,
                        encoder=encoder,
                    )
                finally:
                    if os.path.exists(stage_out):
                        try:
                            os.remove(stage_out)
                        except OSError:
                            pass
            return output_path

    ffmpeg_exe = get_ffmpeg_exe()

    vf_parts = []
    if abs(speed_factor - 1.0) > 0.01:
        pts_mult = 1.0 / max(speed_factor, 0.05)
        vf_parts.append(f"setpts={pts_mult:.4f}*PTS")

    vf_parts.append(f"fps={target_fps}")

    if fit_mode == "blur_pad":
        vf_parts.append(
            f"split[bg][fg];"
            f"[bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},gblur=sigma=55,eq=brightness=-0.14:contrast=1.18:saturation=1.22[bg_out];"
            f"[fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2"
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
        elif enc == "h264_videotoolbox":
            c += [
                "-c:v", "h264_videotoolbox",
                "-q:v", "72",
                "-allow_sw", "1",
                "-pix_fmt", "yuv420p",
            ]
        else:
            c += [
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "11",
                "-pix_fmt", "yuv420p",
            ]
        # Video-only cache: audio is decoded losslessly directly from the original camera file during master mix
        c += ["-an", stage_out]
        return c

    try:
        subprocess.run(_build_cmd(encoder), check=True, capture_output=True)
    except subprocess.CalledProcessError:
        if encoder in ("h264_amf", "h264_videotoolbox"):
            subprocess.run(_build_cmd("libx264"), check=True, capture_output=True)
        else:
            raise

    if mb_cfg:
        from motion_blur import apply_motion_blur_to_video
        try:
            apply_motion_blur_to_video(
                input_path=stage_out,
                output_path=output_path,
                motion_blur_cfg=mb_cfg,
                target_w=target_w,
                target_h=target_h,
                target_fps=target_fps,
                encoder=encoder,
            )
        finally:
            if os.path.exists(stage_out):
                try:
                    os.remove(stage_out)
                except OSError:
                    pass
    return output_path
