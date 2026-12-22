"""
Cinema L1 Optimal-Path Optical Stabilizer (Grundmann et al. CVPR 2011).

100% local, cross-platform (Windows & macOS), zero external installs:
- Pass 1: Multi-threaded FFmpeg decodes a fast 640px grayscale proxy -> OpenCV
  RANSAC optical flow extracts frame-to-frame (dx, dy, d_angle) around frame center.
- Path Solver: SciPy HiGHS sparse linear program minimizes L1 1st/2nd/3rd derivatives
  (constant-velocity fluid-head / motorized slider look, or tripod lock-down) strictly
  bounded inside the exact crop_scale margin (guaranteed zero black borders).
- Pass 2: Multi-threaded FFmpeg decodes at lossless working resolution -> single-pass
  sub-pixel cv2.warpAffine (INTER_CUBIC) combining stabilization + crop_scale + aspect
  framing -> pipes directly into FFmpeg encoder.
"""

import os
import subprocess
import numpy as np
import cv2

try:
    from scipy.optimize import linprog
    HAS_SCIPY_LP = True
except Exception:
    HAS_SCIPY_LP = False

from studio_platform import resolve_ffmpeg_exe


STABILIZE_MODES = {
    "cinema": {"crop_scale": 1.10, "w1": 0.5, "w2": 20.0, "w3": 200.0, "max_rot_deg": 2.5},
    "smooth": {"crop_scale": 1.10, "w1": 0.5, "w2": 20.0, "w3": 200.0, "max_rot_deg": 2.5},
    "gentle": {"crop_scale": 1.06, "w1": 0.25, "w2": 12.0, "w3": 120.0, "max_rot_deg": 1.8},
    "strong": {"crop_scale": 1.14, "w1": 0.5, "w2": 30.0, "w3": 300.0, "max_rot_deg": 3.2},
    "tripod": {"crop_scale": 1.12, "w1": 20.0, "w2": 40.0, "w3": 200.0, "max_rot_deg": 3.0},
}


def parse_stabilize_config(raw_cfg):
    """Normalizes timeline/clip `stabilize` option into a canonical config dict or None."""
    if raw_cfg is None or raw_cfg is False:
        return None
    if isinstance(raw_cfg, str):
        key = raw_cfg.strip().lower()
        if key in ("", "none", "off", "false", "0"):
            return None
        mode = key if key in STABILIZE_MODES else "cinema"
        cfg = dict(STABILIZE_MODES[mode])
        cfg["mode"] = "cinema" if mode == "smooth" else mode
        return cfg
    if raw_cfg is True:
        cfg = dict(STABILIZE_MODES["cinema"])
        cfg["mode"] = "cinema"
        return cfg
    if isinstance(raw_cfg, dict):
        if raw_cfg.get("enabled") is False:
            return None
        mode = str(raw_cfg.get("mode", "cinema")).strip().lower()
        if mode in ("none", "off", "false"):
            return None
        if mode not in STABILIZE_MODES:
            mode = "cinema"
        cfg = dict(STABILIZE_MODES[mode])
        cfg["mode"] = "cinema" if mode == "smooth" else mode
        if raw_cfg.get("crop_scale") is not None:
            cfg["crop_scale"] = float(np.clip(float(raw_cfg["crop_scale"]), 1.03, 1.45))
        if raw_cfg.get("max_rot_deg") is not None:
            cfg["max_rot_deg"] = float(np.clip(float(raw_cfg["max_rot_deg"]), 0.0, 6.0))
        for k in ("w1", "w2", "w3"):
            if raw_cfg.get(k) is not None:
                cfg[k] = float(max(0.0, float(raw_cfg[k])))
        return cfg
    return None


def stabilize_cache_tag(stab_cfg):
    """Returns a deterministic short string for NORM_CACHE_DIR hashing."""
    cfg = parse_stabilize_config(stab_cfg)
    if not cfg:
        return "nostab"
    return (
        f"l1v2_{cfg['mode']}_c{cfg['crop_scale']:.3f}_"
        f"r{cfg['max_rot_deg']:.2f}_w{cfg['w1']:.2f}_{cfg['w2']:.1f}_{cfg['w3']:.1f}"
    )


def solve_l1_optimal_path(raw_path, max_dev, w1=0.5, w2=20.0, w3=200.0):
    """
    Computes the L1-optimal smooth camera path p[t] minimizing:
        w1 * ||D1(p)||_1 + w2 * ||D2(p)||_1 + w3 * ||D3(p)||_1
    subject to |p[t] - raw_path[t]| <= max_dev for all frames t.

    Guarantees zero black borders while producing constant-velocity (fluid-head) pans
    and rock-solid static holds.
    """
    raw = np.asarray(raw_path, dtype=np.float64)
    n = len(raw)
    if n < 5 or max_dev <= 1e-9 or not np.all(np.isfinite(raw)):
        raw_clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        return raw_clean.copy()

    if HAS_SCIPY_LP:
        from scipy.sparse import csc_matrix
        n1, n2, n3 = n - 1, n - 2, n - 3
        n_vars = n + n1 + n2 + n3

        c = np.zeros(n_vars, dtype=np.float64)
        c[n : n + n1] = float(w1)
        c[n + n1 : n + n1 + n2] = float(w2)
        c[n + n1 + n2 :] = float(w3)

        n_rows = 2 * (n1 + n2 + n3)
        b = np.zeros(n_rows, dtype=np.float64)

        # Vectorized COO->CSC construction (~30x faster & ~10x less RAM than lil_matrix Python loops)
        t1 = np.arange(n1, dtype=np.int32)
        r1a = 2 * t1
        r1b = r1a + 1
        rows1 = np.concatenate([r1a, r1a, r1a, r1b, r1b, r1b])
        cols1 = np.concatenate([t1 + 1, t1, n + t1, t1 + 1, t1, n + t1])
        data1 = np.concatenate([
            np.ones(n1), -np.ones(n1), -np.ones(n1),
            -np.ones(n1), np.ones(n1), -np.ones(n1),
        ])

        t2 = np.arange(n2, dtype=np.int32)
        base_r2 = 2 * n1
        off2 = n + n1
        r2a = base_r2 + 2 * t2
        r2b = r2a + 1
        rows2 = np.concatenate([r2a, r2a, r2a, r2a, r2b, r2b, r2b, r2b])
        cols2 = np.concatenate([t2 + 2, t2 + 1, t2, off2 + t2, t2 + 2, t2 + 1, t2, off2 + t2])
        data2 = np.concatenate([
            np.ones(n2), -2.0 * np.ones(n2), np.ones(n2), -np.ones(n2),
            -np.ones(n2), 2.0 * np.ones(n2), -np.ones(n2), -np.ones(n2),
        ])

        t3 = np.arange(n3, dtype=np.int32)
        base_r3 = 2 * (n1 + n2)
        off3 = n + n1 + n2
        r3a = base_r3 + 2 * t3
        r3b = r3a + 1
        rows3 = np.concatenate([r3a, r3a, r3a, r3a, r3a, r3b, r3b, r3b, r3b, r3b])
        cols3 = np.concatenate([t3 + 3, t3 + 2, t3 + 1, t3, off3 + t3, t3 + 3, t3 + 2, t3 + 1, t3, off3 + t3])
        data3 = np.concatenate([
            np.ones(n3), -3.0 * np.ones(n3), 3.0 * np.ones(n3), -np.ones(n3), -np.ones(n3),
            -np.ones(n3), 3.0 * np.ones(n3), -3.0 * np.ones(n3), np.ones(n3), -np.ones(n3),
        ])

        A = csc_matrix(
            (np.concatenate([data1, data2, data3]), (np.concatenate([rows1, rows2, rows3]), np.concatenate([cols1, cols2, cols3]))),
            shape=(n_rows, n_vars),
            dtype=np.float64,
        )

        bounds = [(float(raw[t] - max_dev), float(raw[t] + max_dev)) for t in range(n)]
        bounds += [(0.0, None)] * (n1 + n2 + n3)

        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            return np.clip(res.x[:n], raw - max_dev, raw + max_dev)

    # Fallback: Gaussian-smoothed path strictly clamped to [raw - max_dev, raw + max_dev]
    radius = min(max(n // 8, 5), 30)
    t_ax = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t_ax / max(radius * 0.45, 1.0)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(raw, (radius, radius), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return np.clip(smoothed, raw - max_dev, raw + max_dev)


def _build_decode_time_filters(speed_factor, target_fps):
    vf = []
    if abs(float(speed_factor) - 1.0) > 0.01:
        pts_mult = 1.0 / max(float(speed_factor), 0.05)
        vf.append(f"setpts={pts_mult:.4f}*PTS")
    if target_fps is not None:
        vf.append(f"fps={target_fps}")
    return vf


def extract_camera_motion(
    input_path,
    src_w,
    src_h,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    target_fps=None,
    proxy_w=640,
):
    """
    Pass 1: Extracts per-frame camera motion (dx_norm, dy_norm, da_rad) around frame center
    using multi-threaded FFmpeg grayscale proxy decoding + OpenCV RANSAC optical flow.
    """
    ffmpeg_exe = resolve_ffmpeg_exe()
    scale = proxy_w / float(max(src_w, 1))
    sw = max(int(round(proxy_w)) // 2 * 2, 160)
    sh = max(int(round(src_h * scale)) // 2 * 2, 90)

    vf_parts = _build_decode_time_filters(speed_factor, target_fps)
    vf_parts.append(f"scale={sw}:{sh}:flags=bilinear")

    cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
    if start_sec and float(start_sec) > 0:
        cmd += ["-ss", f"{float(start_sec):.3f}"]
    if duration_sec is not None and float(duration_sec) > 0:
        cmd += ["-t", f"{float(duration_sec):.3f}"]
    cmd += ["-i", input_path]
    cmd += ["-vf", ",".join(vf_parts), "-f", "rawvideo", "-pix_fmt", "gray", "-"]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = sw * sh
    transforms = []
    try:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            return np.zeros((0, 3), dtype=np.float64)

        prev_g = np.frombuffer(raw, dtype=np.uint8).reshape((sh, sw))
        transforms = [(0.0, 0.0, 0.0)]
        cx, cy = sw * 0.5, sh * 0.5

        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            g = np.frombuffer(raw, dtype=np.uint8).reshape((sh, sw))
            pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=280, qualityLevel=0.01, minDistance=18, blockSize=3)
            dx_norm, dy_norm, da = 0.0, 0.0, 0.0
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, pts, None, winSize=(21, 21), maxLevel=3)
                m = st.ravel() == 1
                if int(m.sum()) >= 6:
                    M, _ = cv2.estimateAffinePartial2D(pts[m], nxt[m], method=cv2.RANSAC, ransacReprojThreshold=2.5)
                    if M is not None:
                        da = float(np.arctan2(M[1, 0], M[0, 0]))
                        c_a, s_a = np.cos(da), np.sin(da)
                        dx_px = (c_a * cx - s_a * cy + M[0, 2]) - cx
                        dy_px = (s_a * cx + c_a * cy + M[1, 2]) - cy
                        dx_norm = dx_px / float(sw)
                        dy_norm = dy_px / float(sh)
            transforms.append((dx_norm, dy_norm, da))
            prev_g = g
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    return np.array(transforms, dtype=np.float64)


def compute_shake_metrics(transforms):
    """Returns 1080p-equivalent RMS acceleration and rotation jitter metrics from motion deltas."""
    if len(transforms) < 4:
        return {"rms_acc_x_1080px": 0.0, "rms_acc_y_1080px": 0.0, "rms_rot_acc_deg": 0.0}
    dxs = transforms[1:, 0] * 1920.0
    dys = transforms[1:, 1] * 1080.0
    das = np.degrees(transforms[1:, 2])
    acc_x, acc_y, acc_a = np.diff(dxs), np.diff(dys), np.diff(das)
    return {
        "rms_acc_x_1080px": round(float(np.sqrt(np.mean(acc_x**2))), 3),
        "rms_acc_y_1080px": round(float(np.sqrt(np.mean(acc_y**2))), 3),
        "rms_rot_acc_deg": round(float(np.sqrt(np.mean(acc_a**2))), 4),
    }


def stabilize_and_normalize_clip(
    input_path,
    output_path,
    meta,
    target_w,
    target_h,
    target_fps=25,
    start_sec=0.0,
    duration_sec=None,
    speed_factor=1.0,
    focus_xy=None,
    encoder="libx264",
    crop_scale=1.0,
    stabilize_cfg=None,
):
    """
    Stabilizes and normalizes a video clip in a single lossless 4K warp pass into `output_path`
    (video-only CFR Rec.709 intermediate). Returns (output_path, stats_dict).
    """
    cfg = parse_stabilize_config(stabilize_cfg)
    if not cfg:
        raise ValueError("stabilize_and_normalize_clip called without active stabilize_cfg")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    src_w = int(meta.get("width", 1920))
    src_h = int(meta.get("height", 1080))

    # Effective zoom combines any user focal crop_scale with stabilization margin
    user_crop = float(np.clip(float(crop_scale or 1.0), 1.0, 2.2))
    stab_crop = float(cfg["crop_scale"])
    eff_crop = max(user_crop, stab_crop)

    if focus_xy is not None and focus_xy != "auto" and len(focus_xy) == 2:
        fx, fy = float(focus_xy[0]), float(focus_xy[1])
    else:
        # Use symmetric center [0.5, 0.5] when aspect ratios match so stabilization gets full equal margins
        # on all 4 sides (including roll budget); only use auto_focus_xy for cross-aspect crops (e.g. 16:9->9:16).
        src_ar = src_w / float(max(src_h, 1))
        tgt_ar = target_w / float(max(target_h, 1))
        if abs(src_ar - tgt_ar) < 0.15:
            fx, fy = 0.5, 0.5
        else:
            fxy = meta.get("auto_focus_xy", [0.5, 0.42])
            fx, fy = float(fxy[0]), float(fxy[1])
    fx = float(np.clip(fx, 0.0, 1.0))
    fy = float(np.clip(fy, 0.0, 1.0))

    # Pass 1: Extract optical motion on fast 640p proxy
    tr = extract_camera_motion(
        input_path,
        src_w=src_w,
        src_h=src_h,
        start_sec=start_sec,
        duration_sec=duration_sec,
        speed_factor=speed_factor,
        target_fps=target_fps,
        proxy_w=640,
    )
    n_frames = len(tr)
    if n_frames < 2:
        raise RuntimeError(f"Failed to decode frames for stabilization: {input_path}")

    traj_x = np.cumsum(tr[:, 0])
    traj_y = np.cumsum(tr[:, 1])
    traj_a = np.cumsum(tr[:, 2])

    # Compute exact visible window fraction in source coords (handles 16:9->16:9 AND 16:9->9:16!)
    base_scale = max(target_w / float(max(src_w, 1)), target_h / float(max(src_h, 1)))
    total_scale = base_scale * eff_crop
    vis_w_frac = (target_w / total_scale) / float(max(src_w, 1))
    vis_h_frac = (target_h / total_scale) / float(max(src_h, 1))

    # Clamp focal center so the static visible window stays strictly inside [0, 1]
    half_vw = vis_w_frac * 0.5
    half_vh = vis_h_frac * 0.5
    cx_frac = float(np.clip(fx, half_vw, 1.0 - half_vw))
    cy_frac = float(np.clip(fy, half_vh, 1.0 - half_vh))

    # Exact symmetric margin available on all sides before any pixel leaves [0, 1]
    avail_x = max(0.0, min(cx_frac - half_vw, (1.0 - cx_frac) - half_vw))
    avail_y = max(0.0, min(cy_frac - half_vh, (1.0 - cy_frac) - half_vh))
    min_avail = min(avail_x, avail_y)

    # Reserve a clean fraction of margin for horizon roll, rest for X/Y translation
    aspect = src_w / float(max(src_h, 1))
    max_rot_rad = min(np.radians(float(cfg["max_rot_deg"])), min_avail * 0.35)
    rot_y_cost = abs(np.sin(max_rot_rad)) * half_vw * aspect
    rot_x_cost = abs(np.sin(max_rot_rad)) * half_vh / max(aspect, 0.1)

    # Cap translation budget strictly inside available margin (never negative -> zero black borders)
    max_dx = max(0.0, min(avail_x - rot_x_cost - 0.002, 0.12))
    max_dy = max(0.0, min(avail_y - rot_y_cost - 0.002, 0.12))

    smooth_x = solve_l1_optimal_path(traj_x, max_dx, w1=cfg["w1"], w2=cfg["w2"], w3=cfg["w3"])
    smooth_y = solve_l1_optimal_path(traj_y, max_dy, w1=max(cfg["w1"], 1.2), w2=cfg["w2"], w3=cfg["w3"])
    smooth_a = solve_l1_optimal_path(traj_a, max_rot_rad, w1=max(cfg["w1"], 1.2), w2=cfg["w2"], w3=cfg["w3"])

    corr_x = smooth_x - traj_x
    corr_y = smooth_y - traj_y
    corr_a = smooth_a - traj_a

    # Pass 2: Decode at lossless working resolution (<= src_w, >= target * eff_crop) and warp directly to (target_w, target_h)
    needed_w = int(np.ceil(target_w / max(vis_w_frac, 0.1)))
    needed_h = int(np.ceil(target_h / max(vis_h_frac, 0.1)))
    work_scale = min(1.0, max(needed_w / float(src_w), needed_h / float(src_h)))
    work_w = max(min(src_w, int(round(src_w * work_scale)) // 2 * 2), 64)
    work_h = max(min(src_h, int(round(src_h * work_scale)) // 2 * 2), 64)

    from media_ingest import build_hdr_tonemap_filter, build_h264_encoder_args, read_exact_bytes
    ffmpeg_exe = resolve_ffmpeg_exe()
    eff_fps = float(target_fps or meta.get("fps") or 25.0)
    dec_vf = _build_decode_time_filters(speed_factor, target_fps)
    if meta.get("is_hdr"):
        dec_vf.append(build_hdr_tonemap_filter(meta))
    if work_w != src_w or work_h != src_h:
        dec_vf.append(f"scale={work_w}:{work_h}:flags=lanczos")

    dec_cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
    if start_sec and float(start_sec) > 0:
        dec_cmd += ["-ss", f"{float(start_sec):.3f}"]
    if duration_sec is not None and float(duration_sec) > 0:
        dec_cmd += ["-t", f"{float(duration_sec):.3f}"]
    dec_cmd += ["-i", input_path]
    if dec_vf:
        dec_cmd += ["-vf", ",".join(dec_vf)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    def _build_enc_cmd(enc):
        return [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{target_w}x{target_h}", "-pix_fmt", "bgr24",
            "-r", f"{eff_fps:.6f}", "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        ] + build_h264_encoder_args(enc, crf=11, amf_qp=13, vt_q=72, preset="fast") + ["-an", output_path]

    def _run_warp_pass(enc):
        import tempfile
        tmp_out = output_path + ".tmp.mp4"
        enc_cmd = _build_enc_cmd(enc)
        enc_cmd[-1] = tmp_out
        stderr_file = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=stderr_file)

        frame_bytes = work_w * work_h * 3
        cx_in = cx_frac * work_w
        cy_in = cy_frac * work_h
        cx_out = target_w * 0.5
        cy_out = target_h * 0.5
        s_out = max(target_w / float(work_w), target_h / float(work_h)) * eff_crop

        idx = 0
        try:
            while idx < n_frames:
                raw = read_exact_bytes(dec_proc.stdout, frame_bytes)
                if raw is None:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((work_h, work_w, 3))
                dx = corr_x[idx] * work_w
                dy = corr_y[idx] * work_h
                da = corr_a[idx]
                c_a, s_a = np.cos(da), np.sin(da)
                M = np.array(
                    [
                        [s_out * c_a, -s_out * s_a, cx_out + s_out * (dx - c_a * cx_in + s_a * cy_in)],
                        [s_out * s_a,  s_out * c_a, cy_out + s_out * (dy - s_a * cx_in - c_a * cy_in)],
                    ],
                    dtype=np.float64,
                )
                warped = cv2.warpAffine(
                    frame,
                    M,
                    (target_w, target_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                enc_proc.stdin.write(memoryview(np.ascontiguousarray(warped)))
                idx += 1
        except Exception:
            if dec_proc.poll() is None:
                dec_proc.terminate()
            if enc_proc.poll() is None:
                enc_proc.terminate()
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise
        finally:
            if dec_proc.stdout:
                dec_proc.stdout.close()
            dec_proc.wait()
            if enc_proc.stdin and not enc_proc.stdin.closed:
                enc_proc.stdin.close()

        ret = enc_proc.wait()
        try:
            stderr_file.seek(0)
            enc_err = stderr_file.read().decode("utf-8", errors="replace")
        finally:
            stderr_file.close()
        if ret != 0 or idx == 0 or not os.path.exists(tmp_out):
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise RuntimeError(f"Stabilization encode failed ({enc}, frames={idx}): {enc_err}")
        os.replace(tmp_out, output_path)

    try:
        _run_warp_pass(encoder)
    except RuntimeError:
        if encoder in ("h264_amf", "h264_videotoolbox"):
            _run_warp_pass("libx264")
        else:
            raise

    raw_metrics = compute_shake_metrics(tr)
    smooth_deltas = np.zeros_like(tr)
    smooth_deltas[1:, 0] = np.diff(smooth_x)
    smooth_deltas[1:, 1] = np.diff(smooth_y)
    smooth_deltas[1:, 2] = np.diff(smooth_a)
    planned_metrics = compute_shake_metrics(smooth_deltas)

    stats = {
        "mode": cfg["mode"],
        "effective_crop_scale": round(eff_crop, 3),
        "frames": n_frames,
        "raw_metrics": raw_metrics,
        "planned_smooth_metrics": planned_metrics,
        "peak_corr_x_pct": round(float(np.max(np.abs(corr_x)) * 100.0), 2),
        "peak_corr_y_pct": round(float(np.max(np.abs(corr_y)) * 100.0), 2),
        "peak_corr_rot_deg": round(float(np.degrees(np.max(np.abs(corr_a)))), 2),
    }
    return output_path, stats
