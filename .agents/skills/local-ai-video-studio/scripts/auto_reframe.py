"""
Dynamic Auto-Reframe & Smooth Subject/Face Tracking (YuNet + L1 Optimal-Path)
=============================================================================
Converts wide 16:9 / 4K footage into vertical 9:16 Reels (or any aspect ratio)
by tracking the primary speaker/face frame-by-frame and smoothing the virtual
camera pan with the SciPy HiGHS L1 Optimal-Path solver (virtual gimbal motion).

Memory & Performance Design:
- Pass 1 (Trajectory): samples every `sample_stride` frames (default 4) on a
  320px proxy using OpenCV YuNet (~230 KB ONNX, >150 FPS on CPU, <35 MB RAM),
  with automatic fallback to Haar Cascade if offline.
- Stores ONLY a tiny `(N, 2)` float32 trajectory (~8 KB per 1,000 frames).
- Pass 2 (Streaming Render): decodes 1 source frame at a time, applies lossless
  Lanczos crop centered on the smoothed `[cx(t), cy(t)]`, and pipes straight to FFmpeg.
"""

import os
import subprocess
import cv2
import numpy as np

from media_ingest import _get_face_cascade, get_ffmpeg_exe, inspect_media
from optical_stabilizer import solve_l1_optimal_path
from studio_platform import WHISPER_CACHE_DIR

VISION_MODELS_DIR = os.path.join(os.path.dirname(WHISPER_CACHE_DIR), "vision")
YUNET_MODEL_PATH = os.path.join(VISION_MODELS_DIR, "face_detection_yunet_2023mar.onnx")
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

AUTO_REFRAME_MODES = {
    "gentle": {
        "sample_stride": 5,
        "w1": 0.6,
        "w2": 24.0,
        "w3": 240.0,
        "max_dev": 0.08,
        "headroom_y_offset": 0.06,
    },
    "track_face": {
        "sample_stride": 4,
        "w1": 0.4,
        "w2": 18.0,
        "w3": 180.0,
        "max_dev": 0.05,
        "headroom_y_offset": 0.06,
    },
    "dynamic": {
        "sample_stride": 2,
        "w1": 0.2,
        "w2": 8.0,
        "w3": 80.0,
        "max_dev": 0.03,
        "headroom_y_offset": 0.05,
    },
}


def ensure_yunet_model(allow_download=True):
    """Returns path to the ~230 KB OpenCV YuNet ONNX face detector, auto-downloading once if missing."""
    if os.path.exists(YUNET_MODEL_PATH) and os.path.getsize(YUNET_MODEL_PATH) > 50000:
        return YUNET_MODEL_PATH
    if not allow_download:
        return None
    try:
        import urllib.request
        os.makedirs(VISION_MODELS_DIR, exist_ok=True)
        tmp_path = YUNET_MODEL_PATH + ".tmp"
        urllib.request.urlretrieve(YUNET_MODEL_URL, tmp_path)
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 50000:
            os.replace(tmp_path, YUNET_MODEL_PATH)
            return YUNET_MODEL_PATH
    except Exception:
        pass
    return None


def parse_auto_reframe_config(raw_cfg):
    """Parses `auto_reframe` (bool / str / dict) into a normalized config dict, or None when disabled."""
    if not raw_cfg:
        return None
    if raw_cfg is True:
        mode = "track_face"
        overrides = {}
    elif isinstance(raw_cfg, str):
        mode = raw_cfg.strip().lower()
        if mode in ("none", "off", "false", "0", "static"):
            return None
        if mode in ("true", "auto", "face", "cinema"):
            mode = "track_face"
        if mode not in AUTO_REFRAME_MODES:
            mode = "track_face"
        overrides = {}
    elif isinstance(raw_cfg, dict):
        if raw_cfg.get("enabled") is False:
            return None
        mode = str(raw_cfg.get("mode", "track_face") or "track_face").strip().lower()
        if mode in ("none", "off", "false", "0", "static"):
            return None
        if mode not in AUTO_REFRAME_MODES:
            mode = "track_face"
        overrides = raw_cfg
    else:
        return None

    cfg = dict(AUTO_REFRAME_MODES[mode])
    cfg["mode"] = mode
    if "sample_stride" in overrides and overrides["sample_stride"] is not None:
        cfg["sample_stride"] = max(1, min(15, int(overrides["sample_stride"])))
    if "headroom_y_offset" in overrides and overrides["headroom_y_offset"] is not None:
        cfg["headroom_y_offset"] = float(np.clip(overrides["headroom_y_offset"], -0.15, 0.25))
    return cfg


def reframe_cache_tag(cfg):
    if not cfg:
        return "noreframe"
    return f"rf_{cfg['mode']}_s{cfg['sample_stride']}"


def _create_yunet_detector(proxy_w, proxy_h, allow_download=True):
    """Creates an OpenCV FaceDetectorYN instance for (proxy_w, proxy_h) if available."""
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    model_path = ensure_yunet_model(allow_download=allow_download)
    if not model_path:
        return None
    try:
        return cv2.FaceDetectorYN.create(
            model_path,
            "",
            (int(proxy_w), int(proxy_h)),
            score_threshold=0.62,
            nms_threshold=0.3,
            top_k=10,
        )
    except Exception:
        return None


def detect_primary_face_norm(frame_bgr, yunet_detector=None, prev_xy=None, headroom_y_offset=0.06):
    """Detects the primary subject's face center [cx, cy] in normalized [0..1] coordinates.
    Uses YuNet when provided, falling back cleanly to OpenCV Haar Cascade.
    Returns (xy_or_None, confidence, detector_name)."""
    fh, fw = frame_bgr.shape[:2]
    proxy_w = min(320, max(128, fw))
    scale = proxy_w / float(max(fw, 1))
    proxy_h = max(96, int(round(fh * scale)))
    small = cv2.resize(frame_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)

    candidates = []
    det_name = "none"

    if yunet_detector is not None:
        try:
            yunet_detector.setInputSize((proxy_w, proxy_h))
            _, faces = yunet_detector.detect(small)
            if faces is not None and len(faces) > 0:
                det_name = "yunet"
                for row in faces:
                    x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    score = float(row[14]) if len(row) >= 15 else 0.8
                    area = max(w * h, 1.0)
                    cx = (x + w * 0.5) / float(proxy_w)
                    cy = (y + h * 0.5) / float(proxy_h) + headroom_y_offset
                    candidates.append((cx, cy, area, score))
        except Exception:
            pass

    if not candidates:
        cascade = _get_face_cascade()
        if cascade is not None:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(22, 22))
            if len(faces) > 0:
                det_name = "haar"
                for (x, y, w, h) in faces:
                    area = float(w * h)
                    cx = (x + w * 0.5) / float(proxy_w)
                    cy = (y + h * 0.5) / float(proxy_h) + headroom_y_offset
                    candidates.append((cx, cy, area, 0.75))

    if not candidates:
        return None, 0.0, det_name

    # Pick largest face, with continuity bonus for proximity to previous tracked center
    def _rank(c):
        cx, cy, area, score = c
        prox = 1.0
        if prev_xy is not None:
            dist = float(np.hypot(cx - prev_xy[0], cy - prev_xy[1]))
            prox = max(0.35, 1.0 - dist * 0.9)
        return area * score * prox

    best = max(candidates, key=_rank)
    cx = float(np.clip(best[0], 0.08, 0.92))
    cy = float(np.clip(best[1], 0.10, 0.90))
    return [cx, cy], float(best[3]), det_name


def smooth_trajectory_1d(values, cfg):
    """Smooths a 1D normalized coordinate series using the SciPy HiGHS L1 Optimal-Path solver
    (virtual gimbal: holds still on micro-jitter, pans smoothly on real movement)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= 3:
        return arr.astype(np.float32)

    # solve_l1_optimal_path solves for smoothed path P staying within max_dev of raw_path
    try:
        smoothed = solve_l1_optimal_path(
            arr,
            max_dev=float(cfg.get("max_dev", 0.42)),
            w1=float(cfg.get("w1", 0.5)),
            w2=float(cfg.get("w2", 22.0)),
            w3=float(cfg.get("w3", 220.0)),
        )
        return np.clip(smoothed, 0.08, 0.92).astype(np.float32)
    except Exception:
        # Lightweight Gaussian fallback if LP solver fails
        k = min(max(5, (n // 10) | 1), 21)
        x = np.linspace(-2.0, 2.0, k)
        kern = np.exp(-0.5 * x * x)
        kern /= kern.sum()
        padded = np.pad(arr, k // 2, mode="edge")
        return np.clip(np.convolve(padded, kern, mode="valid"), 0.08, 0.92).astype(np.float32)


def compute_smooth_reframe_trajectory(
    video_path,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    target_fps=25.0,
    cfg=None,
    fallback_xy=(0.5, 0.42),
    allow_download=True,
):
    """Pass 1: Scans `video_path` at strided intervals using YuNet (or Haar fallback),
    interpolates temporary occlusions, and computes a smooth L1 optimal-path `(N, 2)` float32 trajectory."""
    cfg = cfg or AUTO_REFRAME_MODES["track_face"]
    stride = max(1, int(cfg.get("sample_stride", 4)))
    headroom_off = float(cfg.get("headroom_y_offset", 0.06))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for auto-reframe: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0:
        src_fps = 25.0
    src_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

    start_f = max(0, min(src_total - 1, int(round(float(start_sec) * src_fps))))
    if duration_sec is not None and float(duration_sec) > 0:
        end_f = min(src_total, start_f + max(1, int(round(float(duration_sec) * src_fps))))
    else:
        end_f = src_total

    span_src_frames = max(end_f - start_f, 1)
    eff_dur_sec = (span_src_frames / src_fps) / max(float(speed_factor), 0.1)
    num_out_frames = max(1, int(round(eff_dur_sec * float(target_fps))))

    proxy_w = min(320, max(128, src_w))
    proxy_h = max(96, int(round(src_h * (proxy_w / float(max(src_w, 1))))))
    yunet = _create_yunet_detector(proxy_w, proxy_h, allow_download=allow_download)

    sample_indices = list(range(start_f, end_f, stride))
    if not sample_indices or sample_indices[-1] != end_f - 1:
        sample_indices.append(end_f - 1)

    det_t = []
    det_x = []
    det_y = []
    prev_xy = None
    det_used = "none"
    detected_count = 0

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        cur_f = start_f
        sample_set = set(sample_indices)
        while cur_f < end_f:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            if cur_f in sample_set:
                xy, score, dname = detect_primary_face_norm(
                    frm, yunet_detector=yunet, prev_xy=prev_xy, headroom_y_offset=headroom_off
                )
                if xy is not None:
                    det_t.append((cur_f - start_f) / float(max(span_src_frames - 1, 1)))
                    det_x.append(xy[0])
                    det_y.append(xy[1])
                    prev_xy = xy
                    detected_count += 1
                    if dname != "none":
                        det_used = dname
            cur_f += 1
    finally:
        cap.release()

    out_grid = np.linspace(0.0, 1.0, num_out_frames, dtype=np.float64)
    if len(det_t) == 0:
        traj = np.tile(np.asarray(fallback_xy, dtype=np.float32), (num_out_frames, 1))
        return traj, {
            "mode": cfg.get("mode", "track_face"),
            "detector": "fallback_static",
            "samples_checked": len(sample_indices),
            "faces_detected_pct": 0.0,
            "num_out_frames": num_out_frames,
            "mean_shift_norm": 0.0,
            "max_shift_norm": 0.0,
        }

    raw_x = np.interp(out_grid, np.asarray(det_t, dtype=np.float64), np.asarray(det_x, dtype=np.float64))
    raw_y = np.interp(out_grid, np.asarray(det_t, dtype=np.float64), np.asarray(det_y, dtype=np.float64))

    smooth_x = smooth_trajectory_1d(raw_x, cfg)
    smooth_y = smooth_trajectory_1d(raw_y, cfg)
    traj = np.stack([smooth_x, smooth_y], axis=1).astype(np.float32)

    shifts = np.hypot(traj[:, 0] - 0.5, traj[:, 1] - float(fallback_xy[1]))
    stats = {
        "mode": cfg.get("mode", "track_face"),
        "detector": det_used,
        "samples_checked": len(sample_indices),
        "faces_detected_pct": round(100.0 * detected_count / float(max(len(sample_indices), 1)), 1),
        "num_out_frames": num_out_frames,
        "mean_shift_norm": round(float(np.mean(shifts)), 4),
        "max_shift_norm": round(float(np.max(shifts)), 4),
    }
    return traj, stats


def crop_frame_to_reframe(frame_bgr, target_w, target_h, focus_xy, crop_scale=1.0):
    """Crops a single frame centered cleanly on normalized `focus_xy` with zero black borders."""
    fh, fw = frame_bgr.shape[:2]
    target_ar = target_w / float(max(target_h, 1))
    src_ar = fw / float(max(fh, 1))
    zoom = max(1.0, float(crop_scale or 1.0))

    if src_ar > target_ar:
        base_h = fh
        base_w = fh * target_ar
    else:
        base_w = fw
        base_h = fw / max(target_ar, 1e-6)

    crop_w = max(4, min(fw, int(round(base_w / zoom))))
    crop_h = max(4, min(fh, int(round(base_h / zoom))))

    cx = float(np.clip(focus_xy[0], 0.0, 1.0)) * fw
    cy = float(np.clip(focus_xy[1], 0.0, 1.0)) * fh
    x0 = int(round(np.clip(cx - crop_w * 0.5, 0.0, max(0, fw - crop_w))))
    y0 = int(round(np.clip(cy - crop_h * 0.5, 0.0, max(0, fh - crop_h))))

    cropped = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]
    if cropped.shape[1] == target_w and cropped.shape[0] == target_h:
        return cropped
    interp = cv2.INTER_AREA if (target_w < crop_w or target_h < crop_h) else cv2.INTER_LANCZOS4
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def reframe_and_normalize_clip(
    input_path,
    output_path,
    target_w=1080,
    target_h=1920,
    target_fps=25,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    crop_scale=1.0,
    reframe_cfg=None,
    compare_side_by_side=False,
):
    """Streaming 2-pass dynamic auto-reframe normalizer:
    Pass 1 computes the L1-smoothed face trajectory (<40 MB RAM).
    Pass 2 streams 1 frame at a time into FFmpeg H.264 (O(1)-frame RAM)."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024 and not compare_side_by_side:
        return {"status": "cached", "output_path": output_path}

    cfg = parse_auto_reframe_config(reframe_cfg) or AUTO_REFRAME_MODES["track_face"]
    traj, stats = compute_smooth_reframe_trajectory(
        input_path,
        start_sec=start_sec,
        duration_sec=duration_sec,
        speed_factor=speed_factor,
        target_fps=target_fps,
        cfg=cfg,
    )

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for reframe render: {input_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0:
        src_fps = 25.0
    src_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
    start_f = max(0, min(src_total - 1, int(round(float(start_sec) * src_fps))))

    out_w = target_w * 2 if compare_side_by_side else target_w
    out_h = target_h
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24",
        "-r", str(target_fps), "-i", "-",
        "-c:v", "libx264", "-crf", "16", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    num_out = len(traj)

    try:
        last_src_idx = -1
        last_raw = None
        for out_i in range(num_out):
            src_offset = (out_i / float(max(target_fps, 1))) * max(float(speed_factor), 0.1) * src_fps
            src_idx = min(src_total - 1, start_f + int(round(src_offset)))
            if src_idx != last_src_idx or last_raw is None:
                if src_idx != last_src_idx + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
                ok, raw = cap.read()
                if ok and raw is not None:
                    last_raw = raw
                    last_src_idx = src_idx
            if last_raw is None:
                continue

            tracked = crop_frame_to_reframe(last_raw, target_w, target_h, traj[out_i], crop_scale=crop_scale)
            if compare_side_by_side:
                static_frm = crop_frame_to_reframe(last_raw, target_w, target_h, (0.5, 0.42), crop_scale=crop_scale)
                cv2.putText(static_frm, "BEFORE: STATIC CENTER", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(tracked, f"AFTER: AUTO-REFRAME ({cfg['mode']})", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 255, 120), 3, cv2.LINE_AA)
                out_frm = np.hstack([static_frm, tracked])
            else:
                out_frm = tracked
            proc.stdin.write(out_frm.tobytes())
    finally:
        cap.release()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg auto-reframe encode failed (rc={proc.returncode})")

    return {"status": "ok", "output_path": os.path.abspath(output_path), "telemetry": stats}
