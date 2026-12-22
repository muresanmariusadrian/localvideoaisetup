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

import hashlib
import json
import os
import subprocess
import cv2
import numpy as np

from media_ingest import _get_face_cascade, get_ffmpeg_exe, inspect_media
from optical_stabilizer import solve_l1_optimal_path
from studio_platform import WHISPER_CACHE_DIR

VISION_MODELS_DIR = os.path.join(os.path.dirname(WHISPER_CACHE_DIR), "vision")
REFRAME_CACHE_DIR = os.path.join(os.path.dirname(WHISPER_CACHE_DIR), "reframe_cache")
YUNET_MODEL_PATH = os.path.join(VISION_MODELS_DIR, "face_detection_yunet_2023mar.onnx")
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_YUNET_DETECTOR_CACHE = {}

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
    """Returns a process-cached OpenCV FaceDetectorYN instance for (proxy_w, proxy_h),
    suppressing noisy OpenCV dnn5 backend target warnings during creation."""
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    model_path = ensure_yunet_model(allow_download=allow_download)
    if not model_path:
        return None
    cached = _YUNET_DETECTOR_CACHE.get(model_path)
    if cached is not None:
        try:
            cached.setInputSize((int(proxy_w), int(proxy_h)))
            return cached
        except Exception:
            _YUNET_DETECTOR_CACHE.pop(model_path, None)

    prev_log_level = None
    cv_log = getattr(getattr(cv2, "utils", None), "logging", None)
    try:
        if cv_log is not None and hasattr(cv_log, "getLogLevel") and hasattr(cv_log, "setLogLevel"):
            prev_log_level = cv_log.getLogLevel()
            cv_log.setLogLevel(getattr(cv_log, "LOG_LEVEL_ERROR", 2))  # silence harmless dnn5 target WARN
        det = cv2.FaceDetectorYN.create(
            model_path,
            "",
            (int(proxy_w), int(proxy_h)),
            score_threshold=0.62,
            nms_threshold=0.3,
            top_k=10,
        )
        _YUNET_DETECTOR_CACHE[model_path] = det
        return det
    except Exception:
        return None
    finally:
        if prev_log_level is not None and cv_log is not None and hasattr(cv_log, "setLogLevel"):
            try:
                cv_log.setLogLevel(prev_log_level)
            except Exception:
                pass


def detect_primary_face_norm(frame_bgr, yunet_detector=None, prev_xy=None, headroom_y_offset=0.06):
    """Detects the primary subject's face center [cx, cy] in normalized [0..1] coordinates.
    Uses YuNet when provided, falling back cleanly to OpenCV Haar Cascade.
    Returns (xy_or_None, confidence, detector_name)."""
    fh, fw = frame_bgr.shape[:2]
    proxy_w = min(320, max(128, fw))
    scale = proxy_w / float(max(fw, 1))
    proxy_h = max(96, int(round(fh * scale)))
    small = frame_bgr if (fw == proxy_w and fh == proxy_h) else cv2.resize(frame_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)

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


def _reframe_trajectory_cache_path(
    video_path, start_sec, duration_sec, speed_factor, target_fps, cfg, fallback_xy
):
    abs_p = os.path.abspath(video_path)
    try:
        st = os.stat(abs_p)
        sig = f"{st.st_size}_{st.st_mtime_ns}"
    except OSError:
        sig = "0_0"
    dur_key = round(float(duration_sec), 4) if (duration_sec is not None and float(duration_sec) > 0) else None
    payload = (
        f"{abs_p}|{sig}|{round(float(start_sec or 0.0), 4)}|{dur_key}|"
        f"{round(float(speed_factor or 1.0), 4)}|{round(float(target_fps or 25.0), 3)}|"
        f"{cfg.get('mode', 'track_face')}|{int(cfg.get('sample_stride', 4))}|"
        f"{round(float(cfg.get('headroom_y_offset', 0.06)), 4)}|"
        f"{round(float(cfg.get('w1', 0.4)), 3)}|{round(float(cfg.get('w2', 18.0)), 3)}|"
        f"{round(float(cfg.get('w3', 180.0)), 3)}|{round(float(cfg.get('max_dev', 0.05)), 4)}|"
        f"{round(float(fallback_xy[0]), 4)},{round(float(fallback_xy[1]), 4)}|v2"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return os.path.join(REFRAME_CACHE_DIR, f"traj_{digest}.json")


def _read_exact_bytes(stream, n_bytes):
    """Reads exactly n_bytes from a pipe stream, returning None on EOF before n_bytes."""
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def compute_smooth_reframe_trajectory(
    video_path,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    target_fps=25.0,
    cfg=None,
    fallback_xy=(0.5, 0.42),
    allow_download=True,
    use_cache=True,
):
    """Pass 1: Scans `video_path` at strided intervals using fast FFmpeg proxy decoding
    + YuNet (or Haar fallback), caches the L1-smoothed `(N, 2)` float32 trajectory on disk."""
    cfg = cfg or AUTO_REFRAME_MODES["track_face"]
    stride = max(1, int(cfg.get("sample_stride", 4)))
    headroom_off = float(cfg.get("headroom_y_offset", 0.06))
    start_s = max(0.0, float(start_sec or 0.0))
    spd = max(float(speed_factor or 1.0), 0.1)
    tfps = max(float(target_fps or 25.0), 1.0)

    cache_path = _reframe_trajectory_cache_path(
        video_path, start_s, duration_sec, spd, tfps, cfg, fallback_xy
    )
    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            arr = np.asarray(cached.get("traj"), dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 1:
                stats = dict(cached.get("stats") or {})
                stats["cache_hit"] = True
                return arr, stats
        except Exception:
            pass

    meta = inspect_media(video_path, detect_focus=False)
    src_fps = float(meta.get("fps") or 25.0)
    if src_fps <= 1.0:
        src_fps = 25.0
    src_w = int(meta.get("width") or 1920)
    src_h = int(meta.get("height") or 1080)
    src_dur = float(meta.get("duration_sec") or 0.0)
    if src_dur <= 0.0:
        src_dur = max(float(duration_sec or 1.0), 0.1)

    remaining = max(src_dur - start_s, 0.04)
    if duration_sec is not None and float(duration_sec) > 0:
        span_sec = min(remaining, float(duration_sec))
    else:
        span_sec = remaining

    eff_dur_sec = span_sec / spd
    num_out_frames = max(1, int(round(eff_dur_sec * tfps)))

    proxy_w = max(128, (min(320, src_w) // 2) * 2)
    proxy_h = max(96, (int(round(src_h * (proxy_w / float(max(src_w, 1))))) // 2) * 2)
    yunet = _create_yunet_detector(proxy_w, proxy_h, allow_download=allow_download)

    sample_fps = max(1.0, src_fps / float(stride))
    det_t = []
    det_x = []
    det_y = []
    prev_xy = None
    det_used = "none"
    detected_count = 0
    samples_checked = 0

    # Fast FFmpeg input-seek + downscaled proxy pipe (avoids 4K decode in Python)
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.4f}",
        "-i", video_path,
        "-t", f"{span_sec:.4f}",
        "-an", "-sn", "-dn",
        "-vf", f"fps={sample_fps:.4f},scale={proxy_w}:{proxy_h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = proxy_w * proxy_h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sampled_frames_meta = []
    try:
        idx = 0
        while True:
            raw = _read_exact_bytes(proc.stdout, frame_bytes)
            if raw is None:
                break
            frm = np.frombuffer(raw, dtype=np.uint8).reshape((proxy_h, proxy_w, 3))
            xy, score, dname = detect_primary_face_norm(
                frm, yunet_detector=yunet, prev_xy=prev_xy, headroom_y_offset=headroom_off
            )
            samples_checked += 1
            if xy is not None:
                sampled_frames_meta.append((idx, xy[0], xy[1]))
                prev_xy = xy
                detected_count += 1
                if dname != "none":
                    det_used = dname
            idx += 1
    finally:
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        proc.wait()

    if samples_checked > 0:
        denom = float(max(samples_checked - 1, 1))
        for idx, x_val, y_val in sampled_frames_meta:
            det_t.append(idx / denom)
            det_x.append(x_val)
            det_y.append(y_val)
    else:
        # Rare fallback to OpenCV VideoCapture if FFmpeg pipe returned 0 frames
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for auto-reframe: {video_path}")
        src_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
        start_f = max(0, min(src_total - 1, int(round(start_s * src_fps))))
        end_f = min(src_total, start_f + max(1, int(round(span_sec * src_fps))))
        span_src_frames = max(end_f - start_f, 1)
        sample_indices = list(range(start_f, end_f, stride))
        if not sample_indices or sample_indices[-1] != end_f - 1:
            sample_indices.append(end_f - 1)
        sample_set = set(sample_indices)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            cur_f = start_f
            while cur_f < end_f:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                if cur_f in sample_set:
                    samples_checked += 1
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
        stats = {
            "mode": cfg.get("mode", "track_face"),
            "detector": "fallback_static",
            "samples_checked": samples_checked,
            "faces_detected_pct": 0.0,
            "num_out_frames": num_out_frames,
            "mean_shift_norm": 0.0,
            "max_shift_norm": 0.0,
            "cache_hit": False,
        }
    else:
        raw_x = np.interp(out_grid, np.asarray(det_t, dtype=np.float64), np.asarray(det_x, dtype=np.float64))
        raw_y = np.interp(out_grid, np.asarray(det_t, dtype=np.float64), np.asarray(det_y, dtype=np.float64))

        smooth_x = smooth_trajectory_1d(raw_x, cfg)
        smooth_y = smooth_trajectory_1d(raw_y, cfg)
        traj = np.stack([smooth_x, smooth_y], axis=1).astype(np.float32)

        shifts = np.hypot(traj[:, 0] - 0.5, traj[:, 1] - float(fallback_xy[1]))
        stats = {
            "mode": cfg.get("mode", "track_face"),
            "detector": det_used,
            "samples_checked": samples_checked,
            "faces_detected_pct": round(100.0 * detected_count / float(max(samples_checked, 1)), 1),
            "num_out_frames": num_out_frames,
            "mean_shift_norm": round(float(np.mean(shifts)), 4),
            "max_shift_norm": round(float(np.max(shifts)), 4),
            "cache_hit": False,
        }

    if use_cache:
        try:
            os.makedirs(REFRAME_CACHE_DIR, exist_ok=True)
            tmp_path = cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"traj": np.round(traj, 5).tolist(), "stats": stats}, f, separators=(",", ":"))
            os.replace(tmp_path, cache_path)
        except Exception:
            pass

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
    encoder="libx264",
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

    meta = inspect_media(input_path, detect_focus=False)
    src_w = int(meta.get("width") or 1920)
    src_h = int(meta.get("height") or 1080)
    src_dur = float(meta.get("duration_sec") or 0.0)
    start_s = max(0.0, float(start_sec or 0.0))
    spd = max(float(speed_factor or 1.0), 0.1)
    zoom = max(1.0, float(crop_scale or 1.0))

    remaining = max(src_dur - start_s, 0.04) if src_dur > 0 else float(duration_sec or 1.0)
    span_sec = min(remaining, float(duration_sec)) if (duration_sec is not None and float(duration_sec) > 0) else remaining

    # Downscale in FFmpeg ONLY when source exceeds what lossless crop_scale needs (huge win for --preview)
    target_ar = target_w / float(max(target_h, 1))
    src_ar = src_w / float(max(src_h, 1))
    if src_ar > target_ar:
        needed_h = int(np.ceil(target_h * zoom * 1.04))
        decode_h = min(src_h, max(target_h, (needed_h + 1) // 2 * 2))
        decode_w = max(4, (int(round(decode_h * src_ar)) // 2) * 2)
    else:
        needed_w = int(np.ceil(target_w * zoom * 1.04))
        decode_w = min(src_w, max(target_w, (needed_w + 1) // 2 * 2))
        decode_h = max(4, (int(round(decode_w / max(src_ar, 1e-6))) // 2) * 2)

    out_w = target_w * 2 if compare_side_by_side else target_w
    out_h = target_h
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()

    from media_ingest import build_hdr_tonemap_filter, build_h264_encoder_args
    vf_parts = []
    if abs(spd - 1.0) > 1e-4:
        vf_parts.append(f"setpts=PTS/{spd:.6f}")
    vf_parts.append(f"fps={target_fps}")
    if meta.get("is_hdr"):
        vf_parts.append(build_hdr_tonemap_filter(meta))
    if decode_w != src_w or decode_h != src_h:
        vf_parts.append(f"scale={decode_w}:{decode_h}:flags=lanczos")

    dec_cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.4f}",
        "-t", f"{span_sec:.4f}",
        "-i", input_path,
        "-an", "-sn", "-dn",
        "-vf", ",".join(vf_parts),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    tmp_out = output_path + ".rf_tmp.mp4"
    enc_cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24",
        "-r", str(target_fps), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
    ] + build_h264_encoder_args(encoder, crf=14, amf_qp=14, vt_q=72, preset="fast") + ["-movflags", "+faststart", tmp_out]
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    num_out = len(traj)
    dec_frame_bytes = decode_w * decode_h * 3
    frames_written = 0
    last_raw = None

    try:
        for out_i in range(num_out):
            raw_bytes = _read_exact_bytes(dec_proc.stdout, dec_frame_bytes)
            if raw_bytes is not None:
                last_raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((decode_h, decode_w, 3))
            if last_raw is None:
                break

            tracked = crop_frame_to_reframe(last_raw, target_w, target_h, traj[out_i], crop_scale=crop_scale)
            if compare_side_by_side:
                static_frm = crop_frame_to_reframe(last_raw, target_w, target_h, (0.5, 0.42), crop_scale=crop_scale)
                cv2.putText(static_frm, "BEFORE: STATIC CENTER", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(tracked, f"AFTER: AUTO-REFRAME ({cfg['mode']})", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 255, 120), 3, cv2.LINE_AA)
                out_frm = np.hstack([static_frm, tracked])
            else:
                out_frm = tracked
            enc_proc.stdin.write(memoryview(np.ascontiguousarray(out_frm)))
            frames_written += 1
    finally:
        if dec_proc.stdout:
            try:
                dec_proc.stdout.close()
            except Exception:
                pass
        if dec_proc.poll() is None:
            try:
                dec_proc.terminate()
            except Exception:
                pass
        dec_proc.wait()
        if enc_proc.stdin:
            try:
                enc_proc.stdin.close()
            except Exception:
                pass
        enc_proc.wait()

    if enc_proc.returncode != 0 or frames_written == 0 or not os.path.exists(tmp_out):
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        raise RuntimeError(f"FFmpeg auto-reframe encode failed (rc={enc_proc.returncode}, frames={frames_written})")
    os.replace(tmp_out, output_path)

    return {"status": "ok", "output_path": os.path.abspath(output_path), "telemetry": stats}
