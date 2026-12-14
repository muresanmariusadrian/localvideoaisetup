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

    return cfg


def build_alpha_mask(width, height, mask_cfg):
    """Builds a feathered float32 alpha mask of shape (height, width) in [0.0, 1.0]."""
    cfg = parse_mask_config(mask_cfg)
    w, h = int(width), int(height)
    m_type = cfg["type"]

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

    def composite_onto(self, canvas_bgr, layer_bgr, auto_align=False, match_exposure=False):
        """Composites `layer_bgr` onto `canvas_bgr` in-place within the active ROI and returns `canvas_bgr`."""
        if self.empty:
            return canvas_bgr
        if not self._calibrated and (auto_align or match_exposure):
            self.calibrate_once(canvas_bgr, layer_bgr, auto_align=auto_align, match_exposure=match_exposure)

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


def layers_cache_tag(layers_cfg):
    """Deterministic short hash for a clip's layers[] list (for cache keys if needed)."""
    if not layers_cfg:
        return "nolayers"
    payload = json.dumps(layers_cfg, sort_keys=True, default=str)
    return "lyr_" + hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]
