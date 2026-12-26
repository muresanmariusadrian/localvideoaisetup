"""
Video Masking & Multi-Clone Compositor for Local AI Video Studio.

Designed for tripod-locked multi-clone shots (e.g. filming the same person 3 times
on a sofa — left, center, right — and stacking all takes cleanly onto one frame)
as well as general split-screen / polygon / ellipse compositing.

Performance & Memory Design:
- Zero new external dependencies (OpenCV 5 + NumPy only; Windows & macOS).
- Precomputes tight-ROI float32 blend weights (w1, w2) ONCE per layer so only the
  active masked pixels are blended via OpenCV SIMD `cv2.blendLinear`.
- Exposure matching along the feather seam is baked into a 256-entry 3-channel
  uint8 LUT (`cv2.LUT`) — sub-millisecond per frame with zero float32 frame buffers.
- Optional tripod `auto_align` estimates a single sub-pixel affine transform on a
  fast 640px proxy and skips warping when shift < 0.25px.
"""

import hashlib
import json
import os
import numpy as np
import cv2


MASK_PRESETS = {
    "left_third": {"type": "vertical_strip", "x_range": [0.0, 0.334], "y_range": [0.0, 1.0]},
    "center_third": {"type": "vertical_strip", "x_range": [0.333, 0.667], "y_range": [0.0, 1.0]},
    "right_third": {"type": "vertical_strip", "x_range": [0.666, 1.0], "y_range": [0.0, 1.0]},
    "left_half": {"type": "vertical_strip", "x_range": [0.0, 0.5], "y_range": [0.0, 1.0]},
    "right_half": {"type": "vertical_strip", "x_range": [0.5, 1.0], "y_range": [0.0, 1.0]},
    "top_half": {"type": "horizontal_strip", "x_range": [0.0, 1.0], "y_range": [0.0, 0.5]},
    "bottom_half": {"type": "horizontal_strip", "x_range": [0.0, 1.0], "y_range": [0.5, 1.0]},
}

MASK_TYPES = (
    "vertical_strip",
    "horizontal_strip",
    "rect",
    "polygon",
    "ellipse",
    "full",
    "ai_subject",
)


def parse_mask_config(raw_cfg):
    """Normalizes a mask shorthand string or dict into a canonical mask configuration dict."""
    if raw_cfg is None:
        return {
            "type": "full",
            "feather_px": None,
            "feather_pct": 0.025,
            "invert": False,
            "opacity": 1.0,
            "label": "full",
        }

    if isinstance(raw_cfg, str):
        key = raw_cfg.strip().lower()
        if key in MASK_PRESETS:
            cfg = dict(MASK_PRESETS[key])
            cfg["feather_px"] = None
            cfg["feather_pct"] = 0.025
            cfg["invert"] = False
            cfg["opacity"] = 1.0
            cfg["label"] = key
            return cfg
        if key in ("none", "full", "all"):
            return {
                "type": "full",
                "feather_px": 0,
                "feather_pct": 0.0,
                "invert": False,
                "opacity": 1.0,
                "label": "full",
            }
        if key in ("ai_subject", "rembg", "subject"):
            return {
                "type": "ai_subject",
                "model": "birefnet-general-lite",
                "infer_width": 960,
                "feather_px": 2,
                "feather_pct": 0.0,
                "erode_px": 0,
                "empty_diff_thresh": 10.0,
                "empty_min_area_pct": 0.0025,
                "invert": False,
                "opacity": 1.0,
                "label": "ai_subject",
            }
        raise ValueError(
            f"Unknown mask preset '{raw_cfg}'. Valid presets: {sorted(MASK_PRESETS.keys())} "
            f"or a dict with 'type' in {MASK_TYPES}."
        )

    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Mask config must be a preset name or dict, got {type(raw_cfg).__name__}.")

    preset_name = raw_cfg.get("preset")
    base = {}
    if isinstance(preset_name, str) and preset_name.strip().lower() in MASK_PRESETS:
        base = dict(MASK_PRESETS[preset_name.strip().lower()])

    m_type = str(raw_cfg.get("type", base.get("type", "rect"))).strip().lower()
    if m_type in ("rembg", "subject"):
        m_type = "ai_subject"
    if m_type in MASK_PRESETS:
        base = dict(MASK_PRESETS[m_type])
        m_type = base["type"]
    if m_type not in MASK_TYPES:
        raise ValueError(f"Unsupported mask type '{m_type}'. Valid types: {MASK_TYPES}.")

    cfg = {
        "type": m_type,
        "feather_px": int(raw_cfg["feather_px"]) if raw_cfg.get("feather_px") is not None else None,
        "feather_pct": float(raw_cfg.get("feather_pct", 0.025 if m_type != "full" else 0.0)),
        "invert": bool(raw_cfg.get("invert", False)),
        "opacity": float(np.clip(float(raw_cfg.get("opacity", 1.0)), 0.0, 1.0)),
        "label": str(raw_cfg.get("label") or preset_name or m_type),
    }

    if m_type == "vertical_strip":
        xr = raw_cfg.get("x_range", base.get("x_range"))
        if xr is None:
            xr = [float(raw_cfg.get("x0", 0.333)), float(raw_cfg.get("x1", 0.667))]
        yr = raw_cfg.get("y_range", base.get("y_range", [0.0, 1.0]))
        x0, x1 = sorted([float(np.clip(xr[0], 0.0, 1.0)), float(np.clip(xr[1], 0.0, 1.0))])
        y0, y1 = sorted([float(np.clip(yr[0], 0.0, 1.0)), float(np.clip(yr[1], 0.0, 1.0))])
        cfg["x_range"] = [x0, x1]
        cfg["y_range"] = [y0, y1]
    elif m_type == "horizontal_strip":
        yr = raw_cfg.get("y_range", base.get("y_range"))
        if yr is None:
            yr = [float(raw_cfg.get("y0", 0.5)), float(raw_cfg.get("y1", 1.0))]
        xr = raw_cfg.get("x_range", base.get("x_range", [0.0, 1.0]))
        x0, x1 = sorted([float(np.clip(xr[0], 0.0, 1.0)), float(np.clip(xr[1], 0.0, 1.0))])
        y0, y1 = sorted([float(np.clip(yr[0], 0.0, 1.0)), float(np.clip(yr[1], 0.0, 1.0))])
        cfg["x_range"] = [x0, x1]
        cfg["y_range"] = [y0, y1]
    elif m_type == "rect":
        box = raw_cfg.get("box", [0.25, 0.0, 0.75, 1.0])
        if len(box) != 4:
            raise ValueError("Rect mask requires 'box': [x0, y0, x1, y1] in normalized 0..1 coordinates.")
        x0, x1 = sorted([float(np.clip(box[0], 0.0, 1.0)), float(np.clip(box[2], 0.0, 1.0))])
        y0, y1 = sorted([float(np.clip(box[1], 0.0, 1.0)), float(np.clip(box[3], 0.0, 1.0))])
        cfg["box"] = [x0, y0, x1, y1]
    elif m_type == "polygon":
        pts = raw_cfg.get("points", [])
        if not isinstance(pts, (list, tuple)) or len(pts) < 3:
            raise ValueError("Polygon mask requires 'points' with at least 3 [x, y] normalized vertices.")
        cfg["points"] = [[float(np.clip(p[0], 0.0, 1.0)), float(np.clip(p[1], 0.0, 1.0))] for p in pts]
    elif m_type == "ellipse":
        center = raw_cfg.get("center", [0.5, 0.5])
        radii = raw_cfg.get("radii", [0.25, 0.35])
        cfg["center"] = [float(np.clip(center[0], 0.0, 1.0)), float(np.clip(center[1], 0.0, 1.0))]
        cfg["radii"] = [float(np.clip(radii[0], 0.01, 1.0)), float(np.clip(radii[1], 0.01, 1.0))]
        cfg["angle_deg"] = float(raw_cfg.get("angle_deg", 0.0))
    elif m_type == "ai_subject":
        cfg["model"] = str(raw_cfg.get("model", "birefnet-general-lite"))
        cfg["infer_width"] = int(raw_cfg.get("infer_width", 960))
        cfg["feather_px"] = int(raw_cfg.get("feather_px", 2))
        cfg["erode_px"] = int(raw_cfg.get("erode_px", 0))
        cfg["empty_diff_thresh"] = float(raw_cfg.get("empty_diff_thresh", 10.0))
        cfg["empty_min_area_pct"] = float(raw_cfg.get("empty_min_area_pct", 0.0025))
        cfg["shadow_opacity"] = float(np.clip(float(raw_cfg.get("shadow_opacity", 0.0) or 0.0), 0.0, 0.85))
        sh_off = raw_cfg.get("shadow_offset_px", [22, 8])
        cfg["shadow_offset_px"] = [int(sh_off[0]), int(sh_off[1])] if isinstance(sh_off, (list, tuple)) and len(sh_off) == 2 else [22, 8]
        cfg["shadow_blur_px"] = int(raw_cfg.get("shadow_blur_px", 34) or 34)
        cfg["bg_blur_px"] = float(raw_cfg.get("bg_blur_px", 0.0) or 0.0)
        cfg["fg_gain"] = float(raw_cfg.get("fg_gain", 1.0) or 1.0)

    return cfg


def build_alpha_mask(width, height, mask_cfg):
    """Builds a feathered float32 alpha mask of shape (height, width) in [0.0, 1.0]."""
    cfg = parse_mask_config(mask_cfg)
    w, h = int(width), int(height)
    m_type = cfg["type"]

    if m_type == "ai_subject":
        raise ValueError(
            "Dynamic 'ai_subject' masks cannot be built statically; use CompiledLayerMask with per-frame matte_u8."
        )
    if m_type == "full":
        alpha = np.ones((h, w), dtype=np.float32)
    else:
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        if m_type in ("vertical_strip", "horizontal_strip"):
            x0 = int(round(cfg["x_range"][0] * w))
            x1 = int(round(cfg["x_range"][1] * w))
            y0 = int(round(cfg["y_range"][0] * h))
            y1 = int(round(cfg["y_range"][1] * h))
            mask_u8[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
        elif m_type == "rect":
            x0 = int(round(cfg["box"][0] * w))
            y0 = int(round(cfg["box"][1] * h))
            x1 = int(round(cfg["box"][2] * w))
            y1 = int(round(cfg["box"][3] * h))
            mask_u8[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
        elif m_type == "polygon":
            pts = np.array(
                [[int(round(px * (w - 1))), int(round(py * (h - 1)))] for px, py in cfg["points"]],
                dtype=np.int32,
            )
            cv2.fillPoly(mask_u8, [pts], 255)
        elif m_type == "ellipse":
            cx = int(round(cfg["center"][0] * w))
            cy = int(round(cfg["center"][1] * h))
            rx = max(1, int(round(cfg["radii"][0] * w)))
            ry = max(1, int(round(cfg["radii"][1] * h)))
            cv2.ellipse(mask_u8, (cx, cy), (rx, ry), cfg.get("angle_deg", 0.0), 0, 360, 255, -1)

        if cfg["invert"]:
            mask_u8 = cv2.bitwise_not(mask_u8)

        feather_px = cfg["feather_px"]
        if feather_px is None:
            feather_px = int(round(max(0.0, cfg["feather_pct"]) * min(w, h)))
        feather_px = max(0, int(feather_px))

        alpha = mask_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        if feather_px >= 2:
            sigma = max(0.8, feather_px * 0.45)
            # Border replicate preserves 1.0 opacity cleanly along outer frame edges (e.g. x=0 or x=w)
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

    opacity = float(cfg.get("opacity", 1.0))
    if opacity < 0.999:
        alpha *= np.float32(opacity)

    return np.clip(alpha, 0.0, 1.0)


def estimate_tripod_alignment(base_bgr, layer_bgr, max_shift_pct=0.04, max_rot_deg=1.5):
    """Estimates a small sub-pixel Euclidean (dx, dy, angle) alignment matrix M (2x3 float32)
    mapping `layer_bgr` onto `base_bgr` to correct tiny tripod bumps between takes.
    Returns None if shift is negligible (<0.25 px) or alignment confidence is low."""
    h, w = base_bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(w, h, 1)))
    sw = max(int(round(w * scale)), 64)
    sh = max(int(round(h * scale)), 64)

    g_base = cv2.cvtColor(cv2.resize(base_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g_layer = cv2.cvtColor(cv2.resize(layer_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    # First try fast RANSAC on GoodFeaturesToTrack (robust even when the person moved to another couch position!)
    pts0 = cv2.goodFeaturesToTrack(g_layer, maxCorners=260, qualityLevel=0.015, minDistance=12, blockSize=5)
    M_small = None
    if pts0 is not None and len(pts0) >= 12:
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(
            g_layer,
            g_base,
            pts0,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
        )
        if pts1 is not None and st is not None:
            good = st.reshape(-1) == 1
            if int(np.sum(good)) >= 10:
                p0 = pts0[good]
                p1 = pts1[good]
                M_est, inliers = cv2.estimateAffinePartial2D(
                    p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=400, confidence=0.99
                )
                if M_est is not None and inliers is not None and int(np.sum(inliers)) >= 8:
                    M_small = M_est

    # Fallback: phase correlation for pure translation
    if M_small is None:
        (dx_s, dy_s), resp = cv2.phaseCorrelate(g_layer.astype(np.float32), g_base.astype(np.float32))
        if resp < 0.08:
            return None
        M_small = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float64)

    # Validate scale/rotation/shift bounds so subject movement never corrupts the transform
    sx = float(np.hypot(M_small[0, 0], M_small[1, 0]))
    angle_rad = float(np.arctan2(M_small[1, 0], M_small[0, 0]))
    angle_deg = float(np.degrees(angle_rad))
    dx_full = float(M_small[0, 2]) / scale
    dy_full = float(M_small[1, 2]) / scale

    max_dx = max_shift_pct * w
    max_dy = max_shift_pct * h
    if abs(sx - 1.0) > 0.03 or abs(angle_deg) > max_rot_deg or abs(dx_full) > max_dx or abs(dy_full) > max_dy:
        return None
    if abs(dx_full) < 0.25 and abs(dy_full) < 0.25 and abs(angle_deg) < 0.03:
        return None

    c_a = float(np.cos(angle_rad))
    s_a = float(np.sin(angle_rad))
    M_full = np.array(
        [
            [c_a, -s_a, dx_full],
            [s_a, c_a, dy_full],
        ],
        dtype=np.float32,
    )
    return M_full


def estimate_seam_exposure_lut(base_bgr, layer_bgr, alpha_2d_f32):
    """Estimates a subtle per-channel gain+bias 256-entry uint8 LUT (shape 1x256x3) to match
    `layer_bgr` exposure/white-balance to `base_bgr` along the feather seam band.
    Returns None if no meaningful correction is needed."""
    seam = (alpha_2d_f32 > 0.04) & (alpha_2d_f32 < 0.96)
    n_seam = int(np.sum(seam))
    if n_seam < 64:
        return None

    # Subsample seam pixels if huge so estimation takes <2ms even at 4K
    ys, xs = np.where(seam)
    if n_seam > 8000:
        stride = max(1, n_seam // 8000)
        ys, xs = ys[::stride], xs[::stride]

    b_px = base_bgr[ys, xs].astype(np.float32)
    l_px = layer_bgr[ys, xs].astype(np.float32)

    # Reject outlier pixels where subject moved across the seam (keep lower 70% abs diff)
    diff = np.mean(np.abs(b_px - l_px), axis=1)
    thresh = float(np.percentile(diff, 70))
    keep = diff <= max(thresh, 6.0)
    if int(np.sum(keep)) < 32:
        return None

    b_k = b_px[keep]
    l_k = l_px[keep]

    x_idx = np.arange(256, dtype=np.float32)
    lut = np.zeros((1, 256, 3), dtype=np.uint8)
    max_delta = 0.0
    for ch in range(3):
        mb = float(np.median(b_k[:, ch]))
        ml = float(np.median(l_k[:, ch]))
        sb = float(np.std(b_k[:, ch]))
        sl = float(np.std(l_k[:, ch]))
        if sl > 4.0 and sb > 4.0:
            gain = float(np.clip(sb / sl, 0.85, 1.18))
        else:
            gain = 1.0
        bias = float(np.clip(mb - gain * ml, -24.0, 24.0))
        mapped = np.clip(np.round(x_idx * gain + bias), 0, 255).astype(np.uint8)
        lut[0, :, ch] = mapped
        max_delta = max(max_delta, abs(mb - ml), abs(gain - 1.0) * 100.0)

    if max_delta < 1.2:
        return None
    return lut


class CompiledLayerMask:
    """Precomputed ROI-accelerated layer compositor.

    Holds only the tight bounding box of non-zero alpha weights (w1, w2) so per-frame
    compositing uses OpenCV C++ SIMD `cv2.blendLinear` only on active pixels.
    """

    def __init__(self, width, height, mask_cfg, flip_x=False, x_offset_pct=0.0, y_offset_pct=0.0):
        self.width = int(width)
        self.height = int(height)
        self.cfg = parse_mask_config(mask_cfg)
        self.flip_x = bool(flip_x)
        self.x_offset_px = int(round(float(x_offset_pct or 0.0) * self.width))
        self.y_offset_px = int(round(float(y_offset_pct or 0.0) * self.height))
        self.is_dynamic = (self.cfg["type"] == "ai_subject")

        if self.is_dynamic:
            self._alpha_full_u8 = np.zeros((self.height, self.width), dtype=np.uint8)
            self.empty = False
            self.roi = (0, 0, self.width, self.height)
            self.w1 = None
            self.w2 = None
        else:
            alpha_full = build_alpha_mask(self.width, self.height, self.cfg)
            self._alpha_full_u8 = np.clip(np.round(alpha_full * 255.0), 0, 255).astype(np.uint8)

            ys, xs = np.where(alpha_full > 0.002)
            if len(xs) == 0:
                self.empty = True
                self.roi = (0, 0, 0, 0)
                self.w1 = None
                self.w2 = None
            else:
                self.empty = False
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                self.roi = (x0, y0, x1, y1)
                self.w1 = np.ascontiguousarray(alpha_full[y0:y1, x0:x1], dtype=np.float32)
                self.w2 = np.ascontiguousarray(np.float32(1.0) - self.w1, dtype=np.float32)

        self.align_matrix = None
        self.exposure_lut = None
        self._calibrated = False

    def prepare_layer_frame(self, layer_bgr):
        """Applies optional flip, pixel shift, and tripod alignment to `layer_bgr`."""
        frm = layer_bgr
        if frm.shape[1] != self.width or frm.shape[0] != self.height:
            interp = cv2.INTER_AREA if (frm.shape[1] > self.width or frm.shape[0] > self.height) else cv2.INTER_LANCZOS4
            frm = cv2.resize(frm, (self.width, self.height), interpolation=interp)
        if self.flip_x:
            frm = cv2.flip(frm, 1)
        if self.x_offset_px != 0 or self.y_offset_px != 0:
            M_shift = np.array([[1.0, 0.0, float(self.x_offset_px)], [0.0, 1.0, float(self.y_offset_px)]], dtype=np.float32)
            frm = cv2.warpAffine(frm, M_shift, (self.width, self.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if self.align_matrix is not None:
            frm = cv2.warpAffine(frm, self.align_matrix, (self.width, self.height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        return frm

    def calibrate_once(self, base_bgr, layer_bgr, auto_align=False, match_exposure=False):
        """Runs one-shot tripod alignment and/or seam exposure matching on the first frame pair."""
        if self._calibrated or self.empty:
            return
        self._calibrated = True
        pre = self.prepare_layer_frame(layer_bgr)
        if auto_align:
            M = estimate_tripod_alignment(base_bgr, pre)
            if M is not None:
                self.align_matrix = M
                pre = cv2.warpAffine(pre, M, (self.width, self.height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        if match_exposure:
            alpha_f32 = self._alpha_full_u8.astype(np.float32) * np.float32(1.0 / 255.0)
            self.exposure_lut = estimate_seam_exposure_lut(base_bgr, pre, alpha_f32)

    def prepare_mask_frame(self, matte_u8):
        """Applies the same resize, flip, shift, and tripod alignment to a per-frame grayscale matte."""
        m = matte_u8
        if m.ndim == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        if m.shape[1] != self.width or m.shape[0] != self.height:
            m = cv2.resize(m, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if self.flip_x:
            m = cv2.flip(m, 1)
        if self.x_offset_px != 0 or self.y_offset_px != 0:
            M_shift = np.array([[1.0, 0.0, float(self.x_offset_px)], [0.0, 1.0, float(self.y_offset_px)]], dtype=np.float32)
            m = cv2.warpAffine(m, M_shift, (self.width, self.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if self.align_matrix is not None:
            m = cv2.warpAffine(m, self.align_matrix, (self.width, self.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if self.cfg.get("invert", False):
            m = cv2.bitwise_not(m)
        return m

    def composite_onto(self, canvas_bgr, layer_bgr, auto_align=False, match_exposure=False, matte_u8=None):
        """Composites `layer_bgr` onto `canvas_bgr` in-place within the active ROI and returns `canvas_bgr`.
        For `ai_subject` dynamic masks, pass per-frame grayscale `matte_u8`."""
        if self.empty:
            return canvas_bgr
        if not self._calibrated and (auto_align or match_exposure):
            self.calibrate_once(canvas_bgr, layer_bgr, auto_align=auto_align, match_exposure=match_exposure)

        if self.is_dynamic:
            if matte_u8 is None:
                return canvas_bgr
            if int(matte_u8.max()) < 4:
                return canvas_bgr
            m = self.prepare_mask_frame(matte_u8)
            erode_px = int(self.cfg.get("erode_px", 0) or 0)
            if erode_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
                m = cv2.erode(m, k)
            ys, xs = np.where(m > 3)
            if len(xs) == 0:
                return canvas_bgr

            # Optional subtle shallow-DOF rack-focus on background plane proportional to foreground presence
            bg_blur_px = float(self.cfg.get("bg_blur_px", 0.0) or 0.0)
            if bg_blur_px >= 0.4:
                fg_cov = float(len(xs)) / float(max(self.width * self.height, 1))
                # Ramp smoothly from 0% to 100% blur as foreground subject enters frame (saturates at ~6% area)
                ramp = float(np.clip(fg_cov / 0.06, 0.0, 1.0))
                sig_bg = bg_blur_px * ramp
                if sig_bg >= 0.35:
                    canvas_bgr[:] = cv2.GaussianBlur(canvas_bgr, (0, 0), sigmaX=sig_bg, sigmaY=sig_bg)

            # Optional soft directional drop shadow cast by foreground subject onto background plane
            shadow_op = float(self.cfg.get("shadow_opacity", 0.0) or 0.0)
            if shadow_op > 0.01:
                dx_s, dy_s = self.cfg.get("shadow_offset_px", [22, 8])
                sh_blur = max(4, int(self.cfg.get("shadow_blur_px", 34) or 34))
                M_sh = np.array([[1.0, 0.0, float(dx_s)], [0.0, 1.0, float(dy_s)]], dtype=np.float32)
                sh_m = cv2.warpAffine(m, M_sh, (self.width, self.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                sh_pad = sh_blur * 2 + max(abs(dx_s), abs(dy_s)) + 8
                sx0 = max(0, int(xs.min()) - sh_pad)
                sx1 = min(self.width, int(xs.max()) + 1 + sh_pad)
                sy0 = max(0, int(ys.min()) - sh_pad)
                sy1 = min(self.height, int(ys.max()) + 1 + sh_pad)
                sh_f = sh_m[sy0:sy1, sx0:sx1].astype(np.float32) * np.float32(1.0 / 255.0)
                sh_f = cv2.GaussianBlur(sh_f, (0, 0), sigmaX=sh_blur * 0.5, sigmaY=sh_blur * 0.5)
                dark_mult = np.clip(1.0 - sh_f * np.float32(shadow_op), 0.15, 1.0)[:, :, None]
                canvas_bgr[sy0:sy1, sx0:sx1] = np.clip(
                    canvas_bgr[sy0:sy1, sx0:sx1].astype(np.float32) * dark_mult, 0, 255
                ).astype(np.uint8)

            feather_px = int(self.cfg.get("feather_px", 2) or 0)
            pad = max(feather_px * 2, 4)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(self.width, int(xs.max()) + 1 + pad)
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(self.height, int(ys.max()) + 1 + pad)

            pre = self.prepare_layer_frame(layer_bgr)
            # Compensate for MPEG-4 TV-range (16..235) matte caching and solidify interior core
            # so dark foreground clothing (e.g. black pants) is 100.0% opaque with zero bleed-through.
            w1 = (m[y0:y1, x0:x1].astype(np.float32) - np.float32(16.0)) * np.float32(1.0 / 214.0)
            w1 = np.clip(w1, 0.0, 1.0)
            # Snap solid interior (>= 0.85) to 1.000 while preserving smooth anti-aliased edge
            w1 = np.where(w1 >= 0.85, np.float32(1.0), w1)
            if feather_px >= 1:
                w1 = cv2.GaussianBlur(w1, (0, 0), sigmaX=max(0.6, feather_px * 0.55), sigmaY=max(0.6, feather_px * 0.55))
                # Re-pin deep core after feather so interior stays 100.0% opaque
                w1 = np.where(w1 >= 0.96, np.float32(1.0), w1)
            opacity = float(self.cfg.get("opacity", 1.0))
            if opacity < 0.999:
                w1 *= np.float32(opacity)
            w1 = np.ascontiguousarray(np.clip(w1, 0.0, 1.0), dtype=np.float32)
            w2 = np.ascontiguousarray(np.float32(1.0) - w1, dtype=np.float32)

            fg_roi = pre[y0:y1, x0:x1]
            if self.exposure_lut is not None:
                fg_roi = cv2.LUT(fg_roi, self.exposure_lut)
            fg_gain = float(self.cfg.get("fg_gain", 1.0) or 1.0)
            if abs(fg_gain - 1.0) > 0.005:
                fg_roi = np.clip(fg_roi.astype(np.float32) * np.float32(fg_gain), 0, 255).astype(np.uint8)
            bg_roi = canvas_bgr[y0:y1, x0:x1]
            canvas_bgr[y0:y1, x0:x1] = cv2.blendLinear(fg_roi, bg_roi, w1, w2)
            return canvas_bgr

        pre = self.prepare_layer_frame(layer_bgr)
        x0, y0, x1, y1 = self.roi
        fg_roi = pre[y0:y1, x0:x1]
        if self.exposure_lut is not None:
            fg_roi = cv2.LUT(fg_roi, self.exposure_lut)
        bg_roi = canvas_bgr[y0:y1, x0:x1]
        canvas_bgr[y0:y1, x0:x1] = cv2.blendLinear(fg_roi, bg_roi, self.w1, self.w2)
        return canvas_bgr

    def draw_seam_overlay(self, frame_bgr, color_bgr=(60, 255, 140), layer_index=1):
        """Draws the 50% mask contour and feather band onto `frame_bgr` for visual seam QC."""
        if self.empty:
            return frame_bgr
        out = frame_bgr.copy()
        mid_bin = (self._alpha_full_u8 >= 128).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mid_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color_bgr, 2, cv2.LINE_AA)

        # Draw outer feather edge (alpha >= 12) in softer tint
        outer_bin = (self._alpha_full_u8 >= 12).astype(np.uint8) * 255
        outer_cnt, _ = cv2.findContours(outer_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        soft_col = tuple(int(c * 0.6) for c in color_bgr)
        cv2.drawContours(out, outer_cnt, -1, soft_col, 1, cv2.LINE_AA)

        x0, y0, x1, y1 = self.roi
        label = f"L{layer_index}: {self.cfg.get('label', self.cfg['type'])}"
        lx = min(max(x0 + 12, 10), max(10, self.width - 260))
        ly = min(max(y0 + 34 + (layer_index - 1) * 32, 34), max(34, self.height - 20))
        cv2.rectangle(out, (lx - 6, ly - 22), (lx + min(len(label) * 11 + 14, 340), ly + 8), (18, 18, 18), -1)
        cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color_bgr, 2, cv2.LINE_AA)
        return out


def extract_ai_subject_matte_video(
    src_video_path,
    cache_dir,
    model_name="birefnet-general-lite",
    infer_width=960,
    empty_diff_thresh=10.0,
    empty_min_area_pct=0.0025,
    progress_cb=None,
):
    """Pre-extracts and caches a per-frame grayscale AI foreground matte video (using `rembg`).

    - Automatically skips empty frames matching frame 0 (tripod empty-plate optimization) so AI
      inference runs ONLY on frames where the foreground subject is actually present.
    - Caches the resulting grayscale `.mp4` in `cache_dir` so re-renders (color, text, timing)
      are instantaneous.
    """
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(src_video_path)
    key_payload = json.dumps({
        "src": os.path.abspath(src_video_path),
        "mtime": int(st.st_mtime),
        "size": int(st.st_size),
        "model": str(model_name),
        "infer_width": int(infer_width),
        "empty_diff_thresh": round(float(empty_diff_thresh), 3),
        "empty_min_area_pct": round(float(empty_min_area_pct), 5),
        "v": 3,
    }, sort_keys=True)
    tag = hashlib.md5(key_payload.encode("utf-8")).hexdigest()[:14]
    matte_path = os.path.join(cache_dir, f"matte_{model_name}_{tag}.mp4")

    cap_in = cv2.VideoCapture(src_video_path)
    if not cap_in.isOpened():
        raise RuntimeError(f"Cannot open video for AI matting: {src_video_path}")
    fps = cap_in.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap_in.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_in.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(int(cap_in.get(cv2.CAP_PROP_FRAME_COUNT)), 1)

    if os.path.exists(matte_path) and os.path.getsize(matte_path) > 1024:
        cap_chk = cv2.VideoCapture(matte_path)
        n_chk = int(cap_chk.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_chk.release()
        if abs(n_chk - total_frames) <= 2:
            cap_in.release()
            return matte_path

    # Cap max(iw, ih) <= infer_width so 9:16 portrait Reels never decode at 960x1706
    scale_inf = min(1.0, float(infer_width) / float(max(w, h, 1)))
    iw = max(2, int(round(w * scale_inf)) // 2 * 2)
    ih = max(2, int(round(h * scale_inf)) // 2 * 2)

    # Pass 1 (O(1)-RAM streaming): identify active frames & motion x-bands vs frame 0
    active_flags = []
    motion_xbands = []
    changed_ratios = []
    ref_g = None
    bg_lab = None
    min_px = int(round(iw * ih * float(empty_min_area_pct)))
    x_margin = max(int(round(iw * 0.16)), 96)

    while True:
        ok, frm = cap_in.read()
        if not ok:
            break
        if frm.shape[1] != iw or frm.shape[0] != ih:
            frm = cv2.resize(frm, (iw, ih), interpolation=cv2.INTER_AREA)
        if ref_g is None:
            ref_g = cv2.GaussianBlur(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (9, 9), 0)
            bg_lab = cv2.cvtColor(frm, cv2.COLOR_BGR2LAB).astype(np.float32)
        if empty_diff_thresh > 0:
            cur_g = cv2.GaussianBlur(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (9, 9), 0)
            diff = cv2.absdiff(cur_g, ref_g)
            mask_chg = diff > empty_diff_thresh
            changed = int(np.sum(mask_chg))
            changed_ratios.append(float(changed) / float(max(iw * ih, 1)))
            is_act = (changed >= min_px)
            active_flags.append(is_act)
            if is_act:
                xs = np.where(np.any(mask_chg, axis=0))[0]
                if len(xs) > 0:
                    x0 = max(0, int(xs.min()) - x_margin)
                    x1 = min(iw, int(xs.max()) + 1 + x_margin)
                    motion_xbands.append((x0, x1))
                else:
                    motion_xbands.append(None)
            else:
                motion_xbands.append(None)
        else:
            changed_ratios.append(1.0)
            active_flags.append(True)
            motion_xbands.append(None)
    cap_in.release()

    n_frames = len(active_flags)
    if n_frames == 0:
        raise RuntimeError(f"No frames decoded from {src_video_path}")

    if empty_diff_thresh > 0 and n_frames < 3:
        active_flags = [True] * n_frames
        changed_ratios = [1.0] * n_frames
        motion_xbands = [None] * n_frames
    elif empty_diff_thresh > 0:
        # Dilate active window by 2 frames on each side so entries/exits are never clipped
        dilated = list(active_flags)
        for i in range(n_frames):
            if active_flags[i]:
                for j in range(max(0, i - 2), min(n_frames, i + 3)):
                    dilated[j] = True
                    if motion_xbands[j] is None and motion_xbands[i] is not None:
                        motion_xbands[j] = motion_xbands[i]
        active_flags = dilated

    n_active = sum(1 for fl in active_flags if fl)
    if progress_cb:
        progress_cb(f"AI matting ({model_name}): {n_active}/{n_frames} active frames...")

    sess = None
    remove_fn = None
    if n_active > 0:
        from studio_platform import MODEL_CACHE_DIR, get_onnx_providers
        os.environ.setdefault("U2NET_HOME", os.path.join(MODEL_CACHE_DIR, "rembg"))
        try:
            from rembg import remove as remove_fn, new_session
        except ImportError as exc:
            raise RuntimeError(
                "AI subject matting requires 'rembg' (`pip install rembg onnxruntime`)."
            ) from exc
        try:
            sess = new_session(model_name, providers=get_onnx_providers())
        except TypeError:
            sess = new_session(model_name)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    empty_bgr = np.zeros((ih, iw, 3), dtype=np.uint8)

    # Pass 2 (O(1)-RAM streaming): decode 1 frame -> infer matte if active -> write immediately
    tmp_matte = matte_path + ".tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_matte, fourcc, float(fps), (iw, ih), True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for matte cache: {tmp_matte}")

    cap_in2 = cv2.VideoCapture(src_video_path)
    if not cap_in2.isOpened():
        writer.release()
        if os.path.exists(tmp_matte):
            try:
                os.remove(tmp_matte)
            except OSError:
                pass
        raise RuntimeError(f"Cannot reopen video for AI matting pass 2: {src_video_path}")
    done_active = 0
    try:
        for idx in range(n_frames):
            ok, frm = cap_in2.read()
            if not ok or frm is None:
                writer.write(empty_bgr)
                continue
            if not active_flags[idx]:
                writer.write(empty_bgr)
                continue
            if frm.shape[1] != iw or frm.shape[0] != ih:
                frm = cv2.resize(frm, (iw, ih), interpolation=cv2.INTER_AREA)

            # On edge entry/exit frames (<4.5% frame changed), use Lab empty-plate difference
            # so single-image salience models never hallucinate the static background.
            if bg_lab is not None and changed_ratios[idx] < 0.045:
                flab = cv2.cvtColor(frm, cv2.COLOR_BGR2LAB).astype(np.float32)
                d = np.sqrt(
                    (flab[:, :, 0] - bg_lab[:, :, 0]) ** 2
                    + 2.0 * (flab[:, :, 1] - bg_lab[:, :, 1]) ** 2
                    + 2.0 * (flab[:, :, 2] - bg_lab[:, :, 2]) ** 2
                )
                d = cv2.GaussianBlur(d, (5, 5), 0)
                m_u8 = (np.clip((d - 11.0) / 11.0, 0.0, 1.0) * 255.0).astype(np.uint8)
                _, bw = cv2.threshold(m_u8, 100, 255, cv2.THRESH_BINARY)
                bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
                bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
                num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
                clean = np.zeros_like(bw)
                for c in range(1, num):
                    area = stats[c, cv2.CC_STAT_AREA]
                    x_c, w_c = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_WIDTH]
                    touches_lr = (x_c <= 6) or (x_c + w_c >= iw - 6)
                    if area >= 220 and (touches_lr or area >= 1500):
                        clean[labels == c] = 255
                m_u8 = cv2.GaussianBlur(clean, (5, 5), 0)
            else:
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                m_u8 = remove_fn(rgb, session=sess, only_mask=True)
                if m_u8.ndim == 3:
                    m_u8 = m_u8[:, :, 0]
                if m_u8.shape[1] != iw or m_u8.shape[0] != ih:
                    m_u8 = cv2.resize(m_u8, (iw, ih), interpolation=cv2.INTER_LINEAR)
                xb = motion_xbands[idx]
                if xb is not None:
                    m_u8 = m_u8.copy()
                    x0, x1 = xb
                    if x0 > 0:
                        m_u8[:, :x0] = 0
                    if x1 < iw:
                        m_u8[:, x1:] = 0

            writer.write(cv2.cvtColor(m_u8, cv2.COLOR_GRAY2BGR))
            done_active += 1
            if progress_cb and (done_active % 10 == 0 or done_active == n_active):
                progress_cb(f"AI matting ({model_name}): {done_active}/{n_active} frames")
    except Exception:
        writer.release()
        cap_in2.release()
        if os.path.exists(tmp_matte):
            try:
                os.remove(tmp_matte)
            except OSError:
                pass
        raise
    finally:
        cap_in2.release()
        if sess is not None:
            del sess
            import gc
            gc.collect()
    writer.release()
    os.replace(tmp_matte, matte_path)
    return matte_path
