"""
Golden-Standard Look Matcher — Local AI Video Studio
Fits a smooth, regularized 33x33x33 3D .cube LUT + Cinema Subject Relight config
from any reference graded photo (or reference video frame) vs. a raw camera clip.
"""
import json
import os
import subprocess
import cv2
import numpy as np

from studio_platform import resolve_ffmpeg_exe
from transitions_and_fx import apply_color_adjust


def _load_frame(path, timestamp_sec=0.0, crop_scale=1.0, focus_xy=(0.5, 0.35), target_size=(1080, 1920)):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        ff = resolve_ffmpeg_exe()
        # Probe oriented dimensions via ffprobe/ffmpeg pipe at full vertical res
        tw, th = target_size
        if crop_scale > 1.001:
            # Grab full frame first, then apply exact crop_scale + focus_xy in OpenCV
            cmd = [
                ff, "-v", "error", "-ss", f"{float(timestamp_sec):.3f}",
                "-i", path, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ]
            raw = subprocess.check_output(cmd)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to decode video frame from {path} at {timestamp_sec}s")
            ih, iw = img.shape[:2]
            cw = max(16, int(round(iw / float(crop_scale))))
            ch = max(16, int(round(ih / float(crop_scale))))
            fx, fy = float(focus_xy[0]), float(focus_xy[1])
            x0 = max(0, min(iw - cw, int(round(iw * fx - cw / 2.0))))
            y0 = max(0, min(ih - ch, int(round(ih * fy - ch / 2.0))))
            img = img[y0:y0 + ch, x0:x0 + cw]
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        else:
            cmd = [
                ff, "-v", "error", "-ss", f"{float(timestamp_sec):.3f}",
                "-i", path, "-frames:v", "1",
                "-vf", f"scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th}",
                "-f", "image2pipe", "-vcodec", "png", "-",
            ]
            raw = subprocess.check_output(cmd)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to decode video frame from {path} at {timestamp_sec}s")
        return img
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if target_size is not None:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    return img


def _poly2_features(rgb_01):
    """Degree-2 polynomial RGB features (10 terms) for smooth, monotonic color regression."""
    r = rgb_01[:, 0]
    g = rgb_01[:, 1]
    b = rgb_01[:, 2]
    return np.stack([
        np.ones_like(r),
        r, g, b,
        r * r, g * g, b * b,
        r * g, r * b, g * b,
    ], axis=1).astype(np.float64)


def fit_subject_cube_lut(raw_bgr, ref_bgr, output_cube_path, lut_size=33, ridge_alpha=12.0, title="StudioGoldenLook"):
    """Fits a smooth, skin-faithful 33x33x33 3D .cube LUT from raw_bgr -> ref_bgr
    using the subject portrait region (face, hair, shoulders, dark wardrobe, warm lamp)
    so skin tones & black floor match cleanly without wall-vs-skin color cliffs."""
    h, w = raw_bgr.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # Sample portrait subject region (central face + shoulders + torso) so LUT learns pure skin/hair/wardrobe color science
    y0, y1 = int(h * 0.22), int(h * 0.92)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    raw_sub = cv2.resize(raw_bgr[y0:y1, x0:x1], (160, 220), interpolation=cv2.INTER_AREA)
    ref_sub = cv2.resize(ref_bgr[y0:y1, x0:x1], (160, 220), interpolation=cv2.INTER_AREA)

    # Convert BGR -> RGB [0, 1] and pair sorted quantiles + spatial pixels for alignment-tolerant fit
    src_rgb = raw_sub[:, :, ::-1].reshape(-1, 3).astype(np.float64) / 255.0
    dst_rgb = ref_sub[:, :, ::-1].reshape(-1, 3).astype(np.float64) / 255.0

    # Anchor pure neutral endpoints (0,0,0) and (1,1,1) softly + identity prior for stability
    grid_anchor = np.mgrid[0:5, 0:5, 0:5].reshape(3, -1).T.astype(np.float64) / 4.0
    X_data = _poly2_features(src_rgb)
    X_prior = _poly2_features(grid_anchor)

    # Fit delta (dst - src) with Ridge regularization toward identity (delta = 0)
    # Weight data vs prior so in-gamut skin/shadow tones match tightly while out-of-gamut colors stay safe
    Y_delta = dst_rgb - src_rgb
    prior_w = float(len(src_rgb)) * 0.04
    A = X_data.T @ X_data + prior_w * (X_prior.T @ X_prior) + ridge_alpha * np.eye(X_data.shape[1])
    B = X_data.T @ Y_delta
    W = np.linalg.solve(A, B)  # (10, 3)

    # Evaluate on 33x33x33 .cube grid (R varies fastest in standard Adobe .cube format)
    axis = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    grid_rgb = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=1)
    pred_delta = _poly2_features(grid_rgb) @ W
    out_rgb = np.clip(grid_rgb + pred_delta, 0.0, 1.0)

    os.makedirs(os.path.dirname(os.path.abspath(output_cube_path)), exist_ok=True)
    with open(output_cube_path, "w", encoding="utf-8") as f:
        f.write(f'TITLE "{title}"\n')
        f.write(f"LUT_3D_SIZE {lut_size}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n")
        for r_v, g_v, b_v in out_rgb:
            f.write(f"{r_v:.6f} {g_v:.6f} {b_v:.6f}\n")

    return output_cube_path


def estimate_subject_relight(raw_bgr, ref_bgr, lut_path):
    """Estimates optimal subject_relight Power Window parameters by comparing the
    LUT-graded raw frame's upper-right wall against the reference photo's wall."""
    h, w = raw_bgr.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

    lut_only = apply_color_adjust(raw_bgr, {"lut_path": lut_path, "lut_strength": 100.0})

    # Measure upper-right wall in LUT-graded raw vs reference
    wall_raw = lut_only[int(h * 0.04):int(h * 0.22), int(w * 0.55):int(w * 0.92)].mean(axis=(0, 1))[::-1]
    wall_ref = ref_bgr[int(h * 0.04):int(h * 0.22), int(w * 0.55):int(w * 0.92)].mean(axis=(0, 1))[::-1]

    luma_raw = float(0.299 * wall_raw[0] + 0.587 * wall_raw[1] + 0.114 * wall_raw[2])
    luma_ref = float(0.299 * wall_ref[0] + 0.587 * wall_ref[1] + 0.114 * wall_ref[2])
    bg_darken = float(np.clip(1.0 - (luma_ref / max(luma_raw, 1.0)), 0.0, 0.72))

    # Measure if reference wall is noticeably cooler than raw wall
    cool_shift = (wall_ref[2] - wall_ref[0]) - (wall_raw[2] - wall_raw[0])
    bg_tint_strength = float(np.clip(cool_shift / 48.0, 0.0, 0.88))
    bg_tint_rgb = [int(round(np.clip(c, 8, 90))) for c in wall_ref]

    return {
        "mode": "ai_subject",
        "model": "silueta",
        "infer_width": 320,
        "stride": 1,
        "ema": 1.0,
        "erode_px": 1,
        "guided_filter": True,
        "guided_radius": 12,
        "guided_eps": 0.00015,
        "alpha_low": 0.10,
        "alpha_high": 0.92,
        "edge_decontaminate": True,
        "bg_darken": round(bg_darken, 3),
        "bg_tint_rgb": bg_tint_rgb,
        "bg_tint_strength": round(bg_tint_strength, 3),
        "protect_warm_left": 0.90,
        "protect_skin": 0.92,
    }


def fit_optical_slider_nudges(raw_bgr, ref_bgr, base_color_adjust=None):
    """Computes safe optical-only slider nudges (brightness, temperature, tint, highlights)
    to match a shoot's raw frame to the Golden Reference without AI matting or flicker."""
    h, w = raw_bgr.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    graded = apply_color_adjust(raw_bgr, base_color_adjust) if base_color_adjust else raw_bgr

    # Focus on central subject portrait region (face + shoulders)
    y0, y1 = int(h * 0.18), int(h * 0.85)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    g_sub = graded[y0:y1, x0:x1].astype(np.float32)
    r_sub = ref_bgr[y0:y1, x0:x1].astype(np.float32)

    g_luma = 0.114 * g_sub[:, :, 0] + 0.587 * g_sub[:, :, 1] + 0.299 * g_sub[:, :, 2]
    r_luma = 0.114 * r_sub[:, :, 0] + 0.587 * r_sub[:, :, 1] + 0.299 * r_sub[:, :, 2]
    d_bright = float(np.clip((np.median(r_luma) - np.median(g_luma)) * 0.55, -24.0, 24.0))
    d_hi = float(np.clip((np.percentile(r_luma, 92) - np.percentile(g_luma, 92)) * 0.65 - d_bright * 0.5, -28.0, 20.0))

    # Warmth (R - B) and green/magenta tint (G - (R+B)/2)
    g_warm = float(np.mean(g_sub[:, :, 2] - g_sub[:, :, 0]))
    r_warm = float(np.mean(r_sub[:, :, 2] - r_sub[:, :, 0]))
    d_temp = float(np.clip((r_warm - g_warm) * 0.45, -18.0, 18.0))

    g_gm = float(np.mean(g_sub[:, :, 1] - 0.5 * (g_sub[:, :, 2] + g_sub[:, :, 0])))
    r_gm = float(np.mean(r_sub[:, :, 1] - 0.5 * (r_sub[:, :, 2] + r_sub[:, :, 0])))
    d_tint = float(np.clip((g_gm - r_gm) * 0.45, -12.0, 12.0))

    base = dict(base_color_adjust or {})
    return {
        "brightness": round(float(base.get("brightness", 0.0)) + d_bright, 1),
        "temperature": round(float(base.get("temperature", 0.0)) + d_temp, 1),
        "tint": round(float(base.get("tint", 0.0)) + d_tint, 1),
        "highlights": round(float(base.get("highlights", 0.0)) + d_hi, 1),
    }


def build_golden_look(
    source_path,
    reference_path,
    output_cube_path,
    source_sec=0.0,
    ref_sec=0.0,
    crop_scale=1.35,
    focus_xy=(0.50, 0.35),
    compare_jpg_path=None,
    title="StudioGoldenLook",
    optical_only=True,
):
    raw_bgr = _load_frame(source_path, timestamp_sec=source_sec, crop_scale=crop_scale, focus_xy=focus_xy)
    ref_bgr = _load_frame(reference_path, timestamp_sec=ref_sec, crop_scale=1.0, focus_xy=(0.5, 0.5))

    if optical_only:
        presets_path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "presets.json"))
        base_ca = {}
        if os.path.isfile(presets_path):
            with open(presets_path, "r", encoding="utf-8") as pf:
                base_ca = (json.load(pf).get("alexandra_golden_slate") or {}).get("color_adjust") or {}
        nudges = fit_optical_slider_nudges(raw_bgr, ref_bgr, base_color_adjust=base_ca)
        color_adjust = dict(base_ca)
        color_adjust.update(nudges)
        matched_bgr = apply_color_adjust(raw_bgr, color_adjust)
        if compare_jpg_path:
            os.makedirs(os.path.dirname(os.path.abspath(compare_jpg_path)), exist_ok=True)
            pw, ph = 450, 800
            panels = []
            for label, im in [("RAW (cropped)", raw_bgr), ("OPTICAL (Golden Slate)", matched_bgr), ("REFERENCE (Golden)", ref_bgr)]:
                p = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
                cv2.rectangle(p, (0, 0), (pw, 38), (15, 15, 15), -1)
                cv2.putText(p, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
                panels.append(p)
            cv2.imwrite(compare_jpg_path, np.hstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        return {
            "status": "ok",
            "mode": "optical_only",
            "recommended_optical_preset": "alexandra_golden_slate",
            "slider_nudges": nudges,
            "compare_jpg": os.path.abspath(compare_jpg_path) if compare_jpg_path else None,
            "crop_scale": crop_scale,
            "focus_xy": list(focus_xy),
            "color_adjust": color_adjust,
        }

    fit_subject_cube_lut(raw_bgr, ref_bgr, output_cube_path, title=title)
    relight_cfg = estimate_subject_relight(raw_bgr, ref_bgr, output_cube_path)

    color_adjust = {
        "lut_path": output_cube_path.replace("\\", "/"),
        "lut_strength": 92,
        "subject_relight": relight_cfg,
        "clarity": 6,
        "sharpen": 22,
        "denoise": 28,
        "vignette": 14,
    }

    matched_bgr = apply_color_adjust(raw_bgr, color_adjust)

    look_json_path = os.path.splitext(output_cube_path)[0] + "_look.json"
    with open(look_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "crop_scale": crop_scale,
            "focus_xy": list(focus_xy),
            "color_adjust": color_adjust,
        }, f, indent=2)

    if compare_jpg_path:
        os.makedirs(os.path.dirname(os.path.abspath(compare_jpg_path)), exist_ok=True)
        pw, ph = 450, 800
        panels = []
        for label, im in [("RAW (cropped)", raw_bgr), ("MATCHED (LUT + Relight)", matched_bgr), ("REFERENCE (Golden)", ref_bgr)]:
            p = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(p, (0, 0), (pw, 38), (15, 15, 15), -1)
            cv2.putText(p, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(p)
        cv2.imwrite(compare_jpg_path, np.hstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    return {
        "status": "ok",
        "recommended_optical_preset": "alexandra_golden_slate",
        "lut_path": os.path.abspath(output_cube_path),
        "look_json": os.path.abspath(look_json_path),
        "compare_jpg": os.path.abspath(compare_jpg_path) if compare_jpg_path else None,
        "crop_scale": crop_scale,
        "focus_xy": list(focus_xy),
        "color_adjust": color_adjust,
    }
