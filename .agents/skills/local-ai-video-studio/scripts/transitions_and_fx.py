import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
from studio_platform import (
    IS_WINDOWS,
    MODEL_CACHE_DIR,
    get_studio_font_candidates,
    resolve_font_path,
)

# Enable OpenCV OpenCL transparent acceleration on Windows (AMD Radeon 860M);
# on macOS Apple Silicon, OpenCL is deprecated and CPU NEON SIMD is faster & cleaner.
if IS_WINDOWS and cv2.ocl.haveOpenCL():
    cv2.ocl.setUseOpenCL(True)

os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

SUBTITLE_STYLES = [
    "clean_minimal",
    "editorial_warm",
    "instagram_clean",
    "reel_karaoke",
    "cinema_yellow",
    "tiktok_pop",
    "minimal_outline",
]

PRO_TRANSITION_TYPES = [
    "none",
    "dip_to_black",
    "crossfade",
    "luma_fade",
    "focus_rack",
    "zoom_in",
    "bw_fade",
    "whip_pan_right",
    "whip_pan_left",
]

from collections import OrderedDict
_SUBTITLE_PLATE_CACHE = OrderedDict()
_SUBTITLE_PLATE_CACHE_BYTES = 0
_SUBTITLE_PLATE_CACHE_MAX_BYTES = 192 * 1024 * 1024  # 192 MB byte budget (prevents 5-7 GB spikes at 4K)


def _plate_cache_get(key):
    val = _SUBTITLE_PLATE_CACHE.get(key)
    if val is not None:
        _SUBTITLE_PLATE_CACHE.move_to_end(key)
    return val


def _plate_cache_put(key, val):
    global _SUBTITLE_PLATE_CACHE_BYTES
    if key in _SUBTITLE_PLATE_CACHE:
        old = _SUBTITLE_PLATE_CACHE.pop(key)
        if isinstance(old, tuple) and len(old) >= 2:
            _SUBTITLE_PLATE_CACHE_BYTES = max(0, _SUBTITLE_PLATE_CACHE_BYTES - getattr(old[0], "nbytes", 0) - getattr(old[1], "nbytes", 0))
    entry_bytes = (getattr(val[0], "nbytes", 0) + getattr(val[1], "nbytes", 0)) if (isinstance(val, tuple) and len(val) >= 2) else 0
    while _SUBTITLE_PLATE_CACHE and (_SUBTITLE_PLATE_CACHE_BYTES + entry_bytes > _SUBTITLE_PLATE_CACHE_MAX_BYTES or len(_SUBTITLE_PLATE_CACHE) >= 64):
        _, evicted = _SUBTITLE_PLATE_CACHE.popitem(last=False)
        if isinstance(evicted, tuple) and len(evicted) >= 2:
            _SUBTITLE_PLATE_CACHE_BYTES = max(0, _SUBTITLE_PLATE_CACHE_BYTES - getattr(evicted[0], "nbytes", 0) - getattr(evicted[1], "nbytes", 0))
    _SUBTITLE_PLATE_CACHE[key] = val
    _SUBTITLE_PLATE_CACHE_BYTES += entry_bytes


def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def fast_blend_bgr(fg_bgr, bg_bgr, alpha_2d_f32):
    """Blends fg_bgr and bg_bgr using OpenCV's C++/SIMD cv2.blendLinear (13.7x faster than float32 NumPy)."""
    if alpha_2d_f32.ndim == 3:
        alpha_2d_f32 = alpha_2d_f32[:, :, 0]
    w1 = np.ascontiguousarray(alpha_2d_f32, dtype=np.float32)
    w2 = np.subtract(np.float32(1.0), w1, dtype=np.float32)
    return cv2.blendLinear(fg_bgr, bg_bgr, w1, w2)


# ==============================================================================
# CINEMATIC COLOR GRADING ENGINE (LUTs, Curves, Vignette)
# ==============================================================================

_PRESET_LUT_CACHE = {}
_TONE_LUT_CACHE = {}


def _build_channel_lut(gamma=1.0, lift=0.0, gain=1.0, contrast=1.0):
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # Apply lift & gain
    x = x * gain + lift * (1.0 - x)
    # Apply S-curve contrast around 0.5
    if abs(contrast - 1.0) > 1e-3:
        x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    # Apply gamma
    if abs(gamma - 1.0) > 1e-3:
        x = np.power(np.clip(x, 0.0, 1.0), 1.0 / max(gamma, 0.1))
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _get_cached_preset_lut(preset):
    if preset in _PRESET_LUT_CACHE:
        return _PRESET_LUT_CACHE[preset]
    lut = None
    if preset == "cinematic_teal_orange":
        lut = np.dstack([
            _build_channel_lut(gamma=1.04, lift=0.04, gain=0.96, contrast=1.10),
            _build_channel_lut(gamma=1.00, lift=0.01, gain=1.00, contrast=1.08),
            _build_channel_lut(gamma=1.05, lift=-0.02, gain=1.05, contrast=1.12),
        ])
    elif preset == "warm_golden_hour":
        lut = np.dstack([
            _build_channel_lut(gamma=0.92, lift=0.0, gain=0.90, contrast=1.05),
            _build_channel_lut(gamma=1.03, lift=0.01, gain=1.02, contrast=1.06),
            _build_channel_lut(gamma=1.10, lift=0.02, gain=1.07, contrast=1.08),
        ])
    elif preset == "kodak_film":
        lut = np.dstack([
            _build_channel_lut(gamma=0.97, lift=0.05, gain=0.94, contrast=1.09),
            _build_channel_lut(gamma=1.01, lift=0.04, gain=0.98, contrast=1.10),
            _build_channel_lut(gamma=1.04, lift=0.05, gain=1.02, contrast=1.12),
        ])
    elif preset == "moody_matte":
        lut = np.dstack([
            _build_channel_lut(gamma=0.96, lift=0.07, gain=0.92, contrast=1.04),
            _build_channel_lut(gamma=0.95, lift=0.06, gain=0.90, contrast=1.04),
            _build_channel_lut(gamma=0.95, lift=0.06, gain=0.91, contrast=1.04),
        ])
    elif preset == "editorial_warm_clean":
        lut = np.dstack([
            _build_channel_lut(gamma=0.98, lift=0.03, gain=0.96, contrast=1.04),
            _build_channel_lut(gamma=1.02, lift=0.03, gain=1.00, contrast=1.04),
            _build_channel_lut(gamma=1.04, lift=0.03, gain=1.03, contrast=1.05),
        ])
    _PRESET_LUT_CACHE[preset] = lut
    return lut


def _get_cached_tone_luts(brightness, contrast, highlights, shadows, saturation):
    """Builds and caches 1D uint8 LUTs for Y (luma) and Cr/Cb (chroma) in YCrCb space.
    Zero per-frame float32 allocations; preserves Sony S-Cinetone skin tones."""
    key = (
        round(brightness, 1),
        round(contrast, 1),
        round(highlights, 1),
        round(shadows, 1),
        round(saturation, 1),
    )
    if key in _TONE_LUT_CACHE:
        return _TONE_LUT_CACHE[key]
    if len(_TONE_LUT_CACHE) > 128:
        _TONE_LUT_CACHE.clear()

    b = float(np.clip(brightness, -100.0, 100.0)) / 100.0
    c = float(np.clip(contrast, -100.0, 100.0)) / 100.0
    hi = float(np.clip(highlights, -100.0, 100.0)) / 100.0
    sh = float(np.clip(shadows, -100.0, 100.0)) / 100.0
    sat = float(np.clip(saturation, -100.0, 100.0)) / 100.0

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    y = x.copy()

    # 1. Shadows & Highlights (smooth Hermite weights with anchored black/white endpoints like Lightroom)
    if abs(sh) > 1e-4:
        black_anchor = y / (y + 0.06)
        w_sh = black_anchor * np.power(1.0 - y, 2.0) * (1.0 + 1.6 * y)
        y = np.clip(y + sh * 0.42 * w_sh, 0.0, 1.0)
    if abs(hi) > 1e-4:
        white_anchor = (1.0 - y) / ((1.0 - y) + 0.06)
        w_hi = white_anchor * np.power(y, 2.0) * (2.6 - 1.6 * y)
        y = np.clip(y + hi * 0.36 * w_hi, 0.0, 1.0)

    # 2. Brightness (gentle shoulder roll-off to avoid harsh window clipping)
    if abs(b) > 1e-4:
        shoulder = 1.0 - 0.30 * (y * y) if b > 0 else 1.0 - 0.25 * ((1.0 - y) ** 2)
        y = np.clip(y + b * 0.32 * shoulder, 0.0, 1.0)

    # 3. Contrast (smooth S-curve around 0.5)
    if abs(c) > 1e-4:
        c_gain = 1.0 + c * 0.60 if c >= 0 else 1.0 + c * 0.55
        y = np.clip((y - 0.5) * c_gain + 0.5, 0.0, 1.0)

    y_lut = np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)

    # 4. Saturation LUT on Cr/Cb centered at 128
    sat_scale = (1.0 + sat * 0.75) if sat >= 0 else max(0.0, 1.0 + sat)
    cx = np.arange(256, dtype=np.float32)
    c_lut = np.clip(np.round((cx - 128.0) * sat_scale + 128.0), 0, 255).astype(np.uint8)

    res = (y_lut, c_lut)
    _TONE_LUT_CACHE[key] = res
    return res


_CUBE_LUT_CACHE = {}
_VIGNETTE_CACHE = {}
_GRAIN_BANK = None

_SPLIT_TONE_PRESETS = {
    "cool_slate": (0.86, 0.94, 1.08),      # RGB neutral-cool slate shadows
    "cool_teal": (0.82, 0.98, 1.06),       # Subtle cinema teal shadows
    "emerald_subtle": (0.88, 1.03, 0.96),  # Subtle forest emerald tint
    "warm_espresso": (1.06, 0.97, 0.88),   # Cozy rich brown shadows
    "warm_cream": (1.06, 1.01, 0.91),      # Soft creamy skin-safe highlights
    "warm_gold": (1.10, 1.02, 0.86),       # Golden sunlight highlights
    "neutral": (1.0, 1.0, 1.0),
}


def _parse_tint_spec(spec, default_strength=None):
    """Parses a split-tone spec (preset name, '#RRGGBB', or {'color': ..., 'strength': ...})
    into ((r_mul, g_mul, b_mul), strength_0_100)."""
    if not spec:
        return None, 0.0
    strength = float(default_strength) if default_strength is not None else None
    color_val = spec
    if isinstance(spec, dict):
        color_val = spec.get("color") or spec.get("preset") or ""
        if "strength" in spec and spec["strength"] is not None:
            strength = float(spec["strength"])
    if not isinstance(color_val, str):
        return None, 0.0
    key = color_val.strip().lower()
    if not key or key == "none" or key == "neutral":
        return None, 0.0
    if key in _SPLIT_TONE_PRESETS:
        rgb = _SPLIT_TONE_PRESETS[key]
        if strength is None:
            strength = 18.0
        return rgb, float(np.clip(strength, 0.0, 100.0))
    if key.startswith("#") and len(key) == 7:
        try:
            r = int(key[1:3], 16) / 255.0
            g = int(key[3:5], 16) / 255.0
            b = int(key[5:7], 16) / 255.0
            mean_c = max((r + g + b) / 3.0, 1e-4)
            # Normalize around 1.0 so luminance is preserved while hue shifts cleanly
            rgb = (
                float(np.clip(r / mean_c, 0.65, 1.35)),
                float(np.clip(g / mean_c, 0.65, 1.35)),
                float(np.clip(b / mean_c, 0.65, 1.35)),
            )
            if strength is None:
                strength = 18.0
            return rgb, float(np.clip(strength, 0.0, 100.0))
        except ValueError:
            return None, 0.0
    return None, 0.0


def _get_cached_split_tone_lut(shadow_spec, highlight_spec, shadow_strength=None, highlight_strength=None):
    """Builds and caches a 1D 3-channel BGR LUT for smooth Hermite shadow/highlight split-toning.
    Anchors pure black (0) and pure white (255) so blacks stay clean and highlights never clip."""
    sh_rgb, sh_str = _parse_tint_spec(shadow_spec, shadow_strength)
    hi_rgb, hi_str = _parse_tint_spec(highlight_spec, highlight_strength)
    if (sh_rgb is None or sh_str < 0.5) and (hi_rgb is None or hi_str < 0.5):
        return None
    cache_key = ("split_tone", sh_rgb, round(sh_str, 1), hi_rgb, round(hi_str, 1))
    if cache_key in _PRESET_LUT_CACHE:
        return _PRESET_LUT_CACHE[cache_key]

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # Smooth weights with black/white anchors (mirrors Lightroom split-toning falloff)
    w_sh = (x / (x + 0.05)) * np.power(1.0 - x, 2.2)
    w_hi = ((1.0 - x) / ((1.0 - x) + 0.05)) * np.power(x, 2.0)

    lut_bgr = np.empty((1, 256, 3), dtype=np.uint8)
    # Channel order in BGR: idx 0 = B (rgb[2]), idx 1 = G (rgb[1]), idx 2 = R (rgb[0])
    for bgr_idx, rgb_idx in ((0, 2), (1, 1), (2, 0)):
        c = x.copy()
        if sh_rgb is not None and sh_str >= 0.5:
            delta_sh = (sh_rgb[rgb_idx] - 1.0) * (sh_str / 100.0) * 0.45
            c = c + delta_sh * w_sh
        if hi_rgb is not None and hi_str >= 0.5:
            delta_hi = (hi_rgb[rgb_idx] - 1.0) * (hi_str / 100.0) * 0.40
            c = c + delta_hi * w_hi
        lut_bgr[0, :, bgr_idx] = np.clip(np.round(c * 255.0), 0, 255).astype(np.uint8)

    _PRESET_LUT_CACHE[cache_key] = lut_bgr
    return lut_bgr


def load_cube_lut(lut_path):
    """Loads and caches an Adobe .cube 3D LUT file (supports LUT_3D_SIZE 17/33/65 and DOMAIN_MIN/MAX).
    Returns dict {'size': N, 'table': float32(N,N,N,3) in BGR order, 'domain_min': (3,), 'domain_max': (3,)}."""
    if not lut_path or not isinstance(lut_path, str):
        return None
    abs_path = os.path.abspath(os.path.expanduser(lut_path))
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"3D LUT file not found: {abs_path}")
    mtime = os.path.getmtime(abs_path)
    cache_key = (abs_path, mtime)
    if cache_key in _CUBE_LUT_CACHE:
        return _CUBE_LUT_CACHE[cache_key]

    size = None
    domain_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    domain_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    rows = []
    with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE") or upper.startswith("LUT_1D_SIZE"):
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if upper.startswith("DOMAIN_MIN"):
                parts = line.split()[1:4]
                if len(parts) == 3:
                    domain_min = np.array([float(v) for v in parts], dtype=np.float32)
                continue
            if upper.startswith("DOMAIN_MAX"):
                parts = line.split()[1:4]
                if len(parts) == 3:
                    domain_max = np.array([float(v) for v in parts], dtype=np.float32)
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    continue

    if size is None or size < 2 or len(rows) != size * size * size:
        raise ValueError(
            f"Invalid .cube 3D LUT '{abs_path}': expected {size**3 if size else 'N^3'} entries, got {len(rows)}"
        )

    # Adobe .cube ordering: R varies fastest, then G, then B -> shape (B, G, R, 3) in RGB values
    arr_rgb = np.asarray(rows, dtype=np.float32).reshape((size, size, size, 3))
    # Store output values in BGR order so direct lookup produces BGR frames
    arr_bgr = np.ascontiguousarray(arr_rgb[:, :, :, ::-1])
    parsed = {
        "size": size,
        "table_bgr": arr_bgr,
        "domain_min": domain_min,
        "domain_max": domain_max,
        "abs_path": abs_path,
        "mtime": mtime,
    }
    if len(_CUBE_LUT_CACHE) > 8:
        _CUBE_LUT_CACHE.clear()
    _CUBE_LUT_CACHE[cache_key] = parsed
    return parsed


_PIL_CUBE_LUT_CACHE = {}


def _apply_cube_lut(frame_bgr, lut_path, strength_0_100=100.0):
    """Applies a 3D .cube LUT using C-native Pillow ImageFilter.Color3DLUT (~35x faster than
    Python NumPy trilinear indexing: ~22ms vs ~800ms per 1080x1920 frame) with blend strength (0..100)."""
    strength = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    if strength < 0.005 or not lut_path:
        return frame_bgr
    lut = load_cube_lut(lut_path)
    if lut is None:
        return frame_bgr

    mtime_key = (lut["abs_path"], lut["mtime"])
    pil_flt = _PIL_CUBE_LUT_CACHE.get(mtime_key)
    if pil_flt is None:
        from PIL import ImageFilter
        n = int(lut["size"])
        # lut["table_bgr"] has shape (B, G, R, 3) in BGR order -> convert to RGB flat table
        # Pillow Color3DLUT expects (B, G, R) indexing with R varying fastest, RGB channel order
        tbl_rgb = np.ascontiguousarray(lut["table_bgr"][:, :, :, ::-1], dtype=np.float32)
        pil_flt = ImageFilter.Color3DLUT(n, tbl_rgb.reshape(-1, 3))
        if len(_PIL_CUBE_LUT_CACHE) > 8:
            _PIL_CUBE_LUT_CACHE.clear()
        _PIL_CUBE_LUT_CACHE[mtime_key] = pil_flt

    from PIL import Image
    dmin = lut["domain_min"]
    dmax = lut["domain_max"]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if not (np.allclose(dmin, 0.0, atol=1e-4) and np.allclose(dmax, 1.0, atol=1e-4)):
        denom = np.maximum(dmax - dmin, 1e-5)
        rgb = np.clip(((rgb.astype(np.float32) / 255.0) - dmin[None, None, :]) / denom[None, None, :] * 255.0, 0, 255).astype(np.uint8)
    graded_rgb = np.asarray(Image.fromarray(rgb).filter(pil_flt), dtype=np.uint8)
    graded = cv2.cvtColor(graded_rgb, cv2.COLOR_RGB2BGR)
    if strength >= 0.995:
        return graded
    return cv2.addWeighted(graded, strength, frame_bgr, 1.0 - strength, 0)


def _apply_optical_bloom_halation(frame_bgr, bloom_0_100=0.0, halation_0_100=0.0):
    """Emulates a Black Pro-Mist 1/8-1/4 optical diffusion filter (bloom) and subtle
    35mm film halation at 1/4 resolution using screen blending to preserve eye sharpness."""
    b_amt = float(np.clip(bloom_0_100, 0.0, 100.0)) / 100.0
    h_amt = float(np.clip(halation_0_100, 0.0, 100.0)) / 100.0
    if b_amt < 0.005 and h_amt < 0.005:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    qw, qh = max(w // 4, 32), max(h // 4, 32)
    small = cv2.resize(frame_bgr, (qw, qh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    # Rec.709 luma at 1/4 res
    luma = 0.114 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.299 * small[:, :, 2]

    glow_small = np.zeros_like(small)
    if b_amt >= 0.005:
        # Soft-knee highlight isolation above 0.62 so skin highlights bloom gently without muddying shadows
        mask_b = np.clip((luma - 0.62) / 0.38, 0.0, 1.0)
        mask_b = mask_b * mask_b * (3.0 - 2.0 * mask_b)
        hi_b = small * mask_b[:, :, None]
        g_tight = cv2.GaussianBlur(hi_b, (0, 0), sigmaX=max(qw * 0.014, 2.5))
        g_wide = cv2.GaussianBlur(hi_b, (0, 0), sigmaX=max(qw * 0.042, 7.0))
        glow_small += (0.55 * g_tight + 0.45 * g_wide) * (b_amt * 0.42)

    if h_amt >= 0.005:
        # Film halation: warm red-orange scatter around very bright highlights (luma > 0.78)
        mask_h = np.clip((luma - 0.78) / 0.22, 0.0, 1.0)
        mask_h = mask_h * mask_h
        hi_h = small * mask_h[:, :, None]
        hal = cv2.GaussianBlur(hi_h, (0, 0), sigmaX=max(qw * 0.022, 4.0))
        # BGR warm red-orange weighting
        hal[:, :, 0] *= 0.12
        hal[:, :, 1] *= 0.36
        hal[:, :, 2] *= 1.00
        glow_small += hal * (h_amt * 0.45)

    glow_u8 = np.clip(np.round(glow_small * 255.0), 0, 255).astype(np.uint8)
    glow_full = cv2.resize(glow_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    # Pure OpenCV SIMD Screen blend: out = base + (glow - (base * glow) / 255)
    # Zero full-res uint16/float32 NumPy allocations (~10x faster than uint16 NumPy)
    prod = cv2.multiply(frame_bgr, glow_full, scale=1.0 / 255.0)
    return cv2.add(frame_bgr, cv2.subtract(glow_full, prod))


_VIGNETTE_FALLOFF_CACHE = {}


def _apply_cinematic_vignette(frame_bgr, strength_0_100=0.0, midpoint=0.55):
    """Applies a cached smooth radial vignette shifted slightly upward for vertical 9:16 portraits."""
    s = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    if s < 0.005:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    mp = float(np.clip(midpoint, 0.25, 0.85))
    # Quantize strength to 0.02 steps so animated bw_fade ramps don't thrash the cache
    s_q = round(s * 50.0) / 50.0
    key = (h, w, s_q, round(mp, 2))
    vig_u8_3ch = _VIGNETTE_CACHE.get(key)
    if vig_u8_3ch is None:
        if len(_VIGNETTE_CACHE) >= 4:
            _VIGNETTE_CACHE.clear()
        f_key = (h, w, round(mp, 2))
        falloff = _VIGNETTE_FALLOFF_CACHE.get(f_key)
        if falloff is None:
            if len(_VIGNETTE_FALLOFF_CACHE) >= 3:
                _VIGNETTE_FALLOFF_CACHE.clear()
            cy = 0.44 if h > w else 0.50
            yy = (np.linspace(0.0, 1.0, h, dtype=np.float32) - cy) / max(1.0 - cy, cy)
            xx = (np.linspace(0.0, 1.0, w, dtype=np.float32) - 0.5) / 0.5
            r = np.sqrt(xx[None, :] ** 2 + (yy[:, None] * 0.92) ** 2)
            t = np.clip((r - mp) / max(1.42 - mp, 0.25), 0.0, 1.0)
            falloff = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
            _VIGNETTE_FALLOFF_CACHE[f_key] = falloff
        # Max corner darkening capped at ~38% at strength=100 so corners never crush to black
        gain = np.clip(1.0 - (s_q * 0.38) * falloff, 0.55, 1.0)
        vig_u8 = np.clip(np.round(gain * 255.0), 128, 255).astype(np.uint8)
        vig_u8_3ch = np.ascontiguousarray(cv2.merge([vig_u8, vig_u8, vig_u8]))
        _VIGNETTE_CACHE[key] = vig_u8_3ch

    return cv2.multiply(frame_bgr, vig_u8_3ch, scale=1.0 / 255.0)


_GRAIN_SHEET_CACHE = {}


def _get_film_grain_bank():
    """Lazily builds 8 seamless 256x256 organic 35mm halide grain tiles (int16 centered at 0)."""
    global _GRAIN_BANK
    if _GRAIN_BANK is not None:
        return _GRAIN_BANK
    rng = np.random.default_rng(2026035)
    bank = []
    for _ in range(8):
        raw = rng.standard_normal((256, 256)).astype(np.float32)
        padded = np.pad(raw, 2, mode="wrap")
        soft = cv2.GaussianBlur(padded, (3, 3), sigmaX=0.60, borderType=cv2.BORDER_REFLECT_101)[2:-2, 2:-2]
        soft = soft / max(float(np.std(soft)), 1e-4)
        bank.append(np.clip(np.round(soft * 12.0), -42, 42).astype(np.int16))
    _GRAIN_BANK = bank
    return _GRAIN_BANK


def _get_film_grain_sheets(h, w, strength_0_100):
    """Lazily builds and caches 2 pre-tiled (h+128, w+128) positive/negative uint8 grain sheets
    for zero-copy O(1) per-frame slicing + OpenCV SIMD cv2.add/cv2.subtract."""
    key = (h, w, round(float(strength_0_100), 1))
    sheets = _GRAIN_SHEET_CACHE.get(key)
    if sheets is not None:
        return sheets
    if len(_GRAIN_SHEET_CACHE) >= 2:
        _GRAIN_SHEET_CACHE.clear()

    s = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    bank = _get_film_grain_bank()
    th, tw = h + 128, w + 128
    reps_y = (th + 255) // 256
    reps_x = (tw + 255) // 256
    sheets = []
    for idx in range(2):
        tile_scaled = np.round(bank[idx].astype(np.float32) * s).astype(np.int16)
        tiled = np.tile(tile_scaled, (reps_y, reps_x))[:th, :tw]
        pos_u8 = np.ascontiguousarray(np.clip(tiled, 0, 255).astype(np.uint8))
        neg_u8 = np.ascontiguousarray(np.clip(-tiled, 0, 255).astype(np.uint8))
        sheets.append((pos_u8, neg_u8))
    _GRAIN_SHEET_CACHE[key] = sheets
    return sheets


def _apply_film_grain_y(y_ch, strength_0_100=0.0, frame_idx=0):
    """Applies subtle, animated, midtone-weighted luma-only 35mm film grain to Y channel
    using zero-copy pre-tiled sheets and OpenCV SIMD add/subtract."""
    s = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    if s < 0.005:
        return y_ch
    h, w = y_ch.shape
    sheets = _get_film_grain_sheets(h, w, strength_0_100)
    f_idx = int(frame_idx)
    pos_sheet, neg_sheet = sheets[f_idx & 1]
    # Deterministic per-frame O(1) view slice (zero copy, zero allocation!)
    dy = (f_idx * 53 + 17) & 127
    dx = (f_idx * 97 + 31) & 127
    pos_view = pos_sheet[dy : dy + h, dx : dx + w]
    neg_view = neg_sheet[dy : dy + h, dx : dx + w]

    # Midtone protection mask in uint8 (pure blacks & pure whites stay clean)
    if "mid_w_u8_lut" not in _PRESET_LUT_CACHE:
        mx = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        _PRESET_LUT_CACHE["mid_w_u8_lut"] = np.clip(np.round(np.clip(4.0 * mx * (1.0 - mx), 0.18, 1.0) * 255.0), 1, 255).astype(np.uint8)
    mid_w = cv2.LUT(y_ch, _PRESET_LUT_CACHE["mid_w_u8_lut"])
    pos_w = cv2.multiply(pos_view, mid_w, scale=1.0 / 255.0)
    neg_w = cv2.multiply(neg_view, mid_w, scale=1.0 / 255.0)
    return cv2.subtract(cv2.add(y_ch, pos_w), neg_w)


def merge_color_adjust(global_adjust, clip_adjust):
    """Merges per-clip `color_adjust` overrides on top of global `color_adjust`.
    - `clip_adjust is None`: inherits `global_adjust` unchanged.
    - `clip_adjust == {}`: explicitly clears global grade for this clip.
    - `clip_adjust` non-empty dict: inherits all global keys and overrides specified keys."""
    if clip_adjust is None:
        return global_adjust
    if isinstance(clip_adjust, dict):
        if len(clip_adjust) == 0:
            return {}
        merged = dict(global_adjust) if isinstance(global_adjust, dict) else {}
        merged.update(clip_adjust)
        return merged
    return global_adjust


def has_active_color_adjust(adjust_cfg):
    """Returns True if any color/tone/cinema adjustment parameter is active."""
    if not isinstance(adjust_cfg, dict):
        return False
    for k in (
        "brightness", "contrast", "saturation", "highlights", "shadows",
        "clarity", "denoise", "dehaze", "temperature", "tint", "sharpen",
        "bloom", "halation", "vignette", "film_grain",
    ):
        if abs(float(adjust_cfg.get(k, 0.0) or 0.0)) >= 0.5:
            return True
    if adjust_cfg.get("lut_path") and float(adjust_cfg.get("lut_strength", 100.0) or 0.0) >= 0.5:
        return True
    sh_rgb, sh_str = _parse_tint_spec(adjust_cfg.get("shadow_tint"), adjust_cfg.get("shadow_tint_strength"))
    hi_rgb, hi_str = _parse_tint_spec(adjust_cfg.get("highlight_tint"), adjust_cfg.get("highlight_tint_strength"))
    if (sh_rgb is not None and sh_str >= 0.5) or (hi_rgb is not None and hi_str >= 0.5):
        return True
    if adjust_cfg.get("subject_relight"):
        return True
    return False


_SUBJECT_RELIGHT_MASK_CACHE = {}
_SUBJECT_RELIGHT_REMBG_SESSIONS = {}
_SUBJECT_RELIGHT_AI_STATE = {}

SUBJECT_RELIGHT_PRESETS = {
    "studio_slate_fast": {
        "mode": "wall_qualifier",
        "bg_darken": 0.48,
        "bg_tint_rgb": [28, 36, 41],
        "bg_tint_strength": 0.84,
        "protect_warm_left": 0.92,
        "protect_skin": 0.95,
    },
    "studio_slate": {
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
        "feather_sigma": 0.0,
        "bg_darken": 0.48,
        "bg_tint_rgb": [28, 36, 41],
        "bg_tint_strength": 0.80,
        "protect_warm_left": 0.90,
        "protect_skin": 0.92,
    },
    "subtle": {
        "mode": "ai_subject",
        "model": "u2netp",
        "stride": 3,
        "ema": 0.70,
        "erode_px": 1,
        "feather_sigma": 3.0,
        "bg_darken": 0.28,
        "bg_tint_rgb": [30, 38, 44],
        "bg_tint_strength": 0.45,
        "protect_warm_left": 0.85,
    },
}


def _fast_guided_filter(guide_f32, src_f32, radius=10, eps=2e-4, subsample=2):
    """Fast OpenCV box-filter Guided Filter (He et al.) — snaps coarse AI matte onto individual
    stray hair strands in ~10ms with zero wall halo and zero harsh cutout."""
    h, w = src_f32.shape[:2]
    sh, sw = max(h // subsample, 32), max(w // subsample, 32)
    I = cv2.resize(guide_f32, (sw, sh), interpolation=cv2.INTER_AREA)
    p = cv2.resize(src_f32, (sw, sh), interpolation=cv2.INTER_AREA)
    r = max(1, int(radius) // subsample)
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(I, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    mean_Ip = cv2.boxFilter(I * p, -1, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, -1, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, k)
    mean_b = cv2.boxFilter(b, -1, k)
    mean_a_full = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    mean_b_full = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(mean_a_full * guide_f32 + mean_b_full, 0.0, 1.0)


def _get_ai_subject_mask(
    frame_bgr,
    model_name="silueta",
    stride=1,
    ema=0.80,
    erode_px=1,
    feather_sigma=0.0,
    frame_idx=0,
    infer_width=320,
    guided_filter=True,
    guided_radius=10,
    guided_eps=2e-4,
):
    """Computes a Lightroom-grade, temporally smoothed neural foreground subject mask [0..1]
    using cached rembg session + Guided Filter hair-strand refinement."""
    h, w = frame_bgr.shape[:2]
    state = _SUBJECT_RELIGHT_AI_STATE.get(model_name)
    need_infer = (
        state is None
        or state.get("shape") != (h, w)
        or int(frame_idx) <= 0
        or (int(frame_idx) - int(state.get("last_idx", -999))) >= max(int(stride), 1)
        or int(frame_idx) < int(state.get("last_idx", 0))
    )
    if need_infer:
        sess = _SUBJECT_RELIGHT_REMBG_SESSIONS.get(model_name)
        if sess is None:
            from rembg import new_session
            from studio_platform import get_onnx_providers
            try:
                sess = new_session(model_name, providers=get_onnx_providers())
            except TypeError:
                sess = new_session(model_name)
            _SUBJECT_RELIGHT_REMBG_SESSIONS[model_name] = sess
        from rembg import remove
        sw = max(160, int(infer_width or 320))
        sh = max(64, int(round(h * (sw / float(max(w, 1))))))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_u8 = remove(small[:, :, ::-1], session=sess, only_mask=True)
        if erode_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
            mask_u8 = cv2.erode(mask_u8, k, iterations=1)
        m_new = mask_u8.astype(np.float32) * (1.0 / 255.0)
        if state is not None and state.get("shape") == (h, w) and int(frame_idx) > int(state.get("last_idx", -1)):
            prev_small = state.get("mask_small")
            if prev_small is not None and prev_small.shape == m_new.shape:
                mask_diff = float(np.mean(np.abs(m_new - prev_small)))
                if mask_diff < 0.022 and (int(frame_idx) - int(state.get("last_idx", -1))) <= max(int(stride), 1) + 1:
                    alpha_ema = float(np.clip(ema, 0.5, 1.0))
                    m_new = alpha_ema * m_new + (1.0 - alpha_ema) * prev_small
        m_full = cv2.resize(m_new, (w, h), interpolation=cv2.INTER_LINEAR)
        if guided_filter:
            guide = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            m_full = _fast_guided_filter(guide, m_full, radius=guided_radius, eps=guided_eps, subsample=2)
        elif feather_sigma >= 0.5:
            m_full = cv2.GaussianBlur(m_full, (0, 0), sigmaX=float(feather_sigma))
        m_full = np.clip(m_full, 0.0, 1.0)
        _SUBJECT_RELIGHT_AI_STATE[model_name] = {
            "shape": (h, w),
            "last_idx": int(frame_idx),
            "mask_small": m_new,
            "mask_full": m_full,
        }
        return m_full
    return state["mask_full"]


def unload_subject_relight_cache():
    """Frees cached full-resolution AI subject relight masks & rembg sessions after render."""
    _SUBJECT_RELIGHT_AI_STATE.clear()
    _SUBJECT_RELIGHT_REMBG_SESSIONS.clear()


def _get_slate_bg_lut(bg_darken, bg_tint_str, bg_tint_rgb, pure_tint_only=False):
    tr, tg, tb = [float(c) for c in bg_tint_rgb[:3]]
    tag = "nat" if pure_tint_only else "gray"
    key = ("slate_bglut", tag, round(bg_darken, 3), round(bg_tint_str, 3), int(tr), int(tg), int(tb))
    lut = _PRESET_LUT_CACHE.get(key)
    if lut is None:
        xv = np.arange(256, dtype=np.float32)
        lref = np.clip(xv / (0.30 * 255.0), 0.0, 1.6)
        lut = np.empty((1, 256, 3), dtype=np.uint8)
        if pure_tint_only:
            lut[0, :, 0] = np.clip(tb * lref, 0, 255).astype(np.uint8)
            lut[0, :, 1] = np.clip(tg * lref, 0, 255).astype(np.uint8)
            lut[0, :, 2] = np.clip(tr * lref, 0, 255).astype(np.uint8)
        else:
            base = xv * (1.0 - bg_darken) * (1.0 - bg_tint_str)
            lut[0, :, 0] = np.clip(base + (tb * lref) * bg_tint_str, 0, 255).astype(np.uint8)
            lut[0, :, 1] = np.clip(base + (tg * lref) * bg_tint_str, 0, 255).astype(np.uint8)
            lut[0, :, 2] = np.clip(base + (tr * lref) * bg_tint_str, 0, 255).astype(np.uint8)
        _PRESET_LUT_CACHE[key] = lut
    return lut


def _apply_subject_relight(frame_bgr, relight_spec, frame_idx=0):
    """Opt-in / experimental Cinema Subject/Background Relight (prefer pure optical
    presets like `alexandra_golden_slate` for zero flicker and 10x faster renders)."""
    if not relight_spec:
        return frame_bgr
    if isinstance(relight_spec, str):
        cfg = dict(SUBJECT_RELIGHT_PRESETS.get(relight_spec.strip().lower(), SUBJECT_RELIGHT_PRESETS["studio_slate"]))
    elif isinstance(relight_spec, bool):
        cfg = dict(SUBJECT_RELIGHT_PRESETS["studio_slate"])
    elif isinstance(relight_spec, dict):
        base_name = str(relight_spec.get("preset", "studio_slate")).strip().lower()
        cfg = dict(SUBJECT_RELIGHT_PRESETS.get(base_name, SUBJECT_RELIGHT_PRESETS["studio_slate"]))
        cfg.update(relight_spec)
    else:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    mode = str(cfg.get("mode", "ai_subject")).strip().lower()
    cx = float(cfg.get("cx", 0.50))
    cy = float(cfg.get("cy", 0.48))
    rx = max(float(cfg.get("rx", 0.34)), 0.05)
    ry = max(float(cfg.get("ry", 0.42)), 0.05)
    feather = max(float(cfg.get("feather", 0.30)), 0.05)
    bg_darken = float(np.clip(cfg.get("bg_darken", 0.48), 0.0, 0.85))
    bg_tint_rgb = cfg.get("bg_tint_rgb", [28, 36, 41])
    bg_tint_str = float(np.clip(cfg.get("bg_tint_strength", 0.80), 0.0, 1.0))
    protect_warm_left = float(np.clip(cfg.get("protect_warm_left", 0.90), 0.0, 1.0))

    if mode in ("wall_qualifier", "qualifier", "fast_slate"):
        # Blazing-fast (~18ms/frame) DaVinci-style zero-halo Luma+Chroma Wall Qualifier:
        # Per-pixel color/luma keying lets stray hairs blend organically into the cool slate wall
        # with zero spatial blur halo, zero AI flicker, and 100% protected face/arms/warm lamp.
        qkey = ("wq_spatial", w, h)
        sp_cached = _SUBJECT_RELIGHT_MASK_CACHE.get(qkey)
        if sp_cached is None:
            qw, qh = max(w // 8, 32), max(h // 8, 32)
            yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
            xn = xx / float(max(qw - 1, 1))
            yn = yy / float(max(qh - 1, 1))
            # Soft inner face & lower-arm/torso safety core (stays well inside silhouette so hair edge is 100% optical)
            d_face = np.sqrt(((xn - 0.50) / 0.16) ** 2 + ((yn - 0.39) / 0.15) ** 2)
            m_face_q = 1.0 - smootherstep(np.clip((d_face - 0.72) / 0.52, 0.0, 1.0))
            d_body = np.sqrt(((xn - 0.50) / 0.36) ** 2 + ((yn - 0.86) / 0.28) ** 2)
            m_body_q = 1.0 - smootherstep(np.clip((d_body - 0.65) / 0.55, 0.0, 1.0))
            m_core_q = np.maximum(m_face_q, m_body_q * 0.92)
            lx = smootherstep(np.clip((0.36 - xn) / 0.22, 0.0, 1.0))
            ly = smootherstep(np.clip((yn - 0.28) / 0.16, 0.0, 1.0)) * smootherstep(np.clip((0.88 - yn) / 0.16, 0.0, 1.0))
            m_left_q = lx * ly
            m_core = cv2.resize(m_core_q, (w, h), interpolation=cv2.INTER_LINEAR)
            m_left_full = cv2.resize(m_left_q, (w, h), interpolation=cv2.INTER_LINEAR)
            if len(_SUBJECT_RELIGHT_MASK_CACHE) > 8:
                _SUBJECT_RELIGHT_MASK_CACHE.clear()
            _SUBJECT_RELIGHT_MASK_CACHE[qkey] = (m_core, m_left_full)
        else:
            m_core, m_left_full = sp_cached

        # Compute per-pixel luma/chroma wall matte at 1/2 res (crisp 1px feather -> zero hair halo!)
        hw, hh = max(w // 2, 64), max(h // 2, 64)
        half_f = cv2.resize(frame_bgr, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        hb, hg, hr = half_f[:, :, 0], half_f[:, :, 1], half_f[:, :, 2]
        hluma = 0.114 * hb + 0.587 * hg + 0.299 * hr
        # Hair is dark (<0.15), wall is smooth mid-taupe (0.18..0.44)
        w_dark = np.clip((hluma - 0.15) / 0.09, 0.0, 1.0)
        w_bright = 1.0 - np.clip((hluma - 0.36) / 0.14, 0.0, 1.0)
        hsat = np.maximum(hr, np.maximum(hg, hb)) - np.minimum(hr, np.minimum(hg, hb))
        w_sat = 1.0 - np.clip((hsat - 0.16) / 0.12, 0.0, 1.0)
        # Warm skin shield (protects face, hands, forearms even in shadow)
        protect_skin = float(np.clip(cfg.get("protect_skin", 0.95), 0.0, 1.0))
        sk_r = np.clip((hr - 0.24) / 0.14, 0.0, 1.0)
        sk_rg = np.clip((hr - hg - 0.05) / 0.08, 0.0, 1.0)
        sk_gb = np.clip((hg - hb - 0.015) / 0.06, 0.0, 1.0)
        sk_shield = sk_r * sk_rg * sk_gb * protect_skin
        # Warm left-lamp chroma shield
        lamp_ch = np.clip((hr - hb - 0.08) / 0.14, 0.0, 1.0) * np.clip((hr - 0.16) / 0.16, 0.0, 1.0)
        m_left_h = cv2.resize(m_left_full, (hw, hh), interpolation=cv2.INTER_AREA)
        m_core_h = cv2.resize(m_core, (hw, hh), interpolation=cv2.INTER_AREA)
        m_bg_h = w_dark * w_bright * w_sat * (1.0 - sk_shield) * (1.0 - m_core_h * 0.95) * (1.0 - m_left_h * lamp_ch * protect_warm_left)
        m_bg_h = cv2.GaussianBlur(m_bg_h, (3, 3), 0.7)
        m_bg = cv2.resize(np.clip(m_bg_h, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)

        # Ultra-fast luminance-keyed cool-slate background image + C++/SIMD cv2.blendLinear!
        bg_lut = _get_slate_bg_lut(bg_darken, bg_tint_str, bg_tint_rgb, pure_tint_only=False)
        gray_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        bg_bgr = cv2.LUT(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), bg_lut)
        return fast_blend_bgr(bg_bgr, frame_bgr, m_bg)

    # Spatial left-lamp shield mask (cached per resolution)
    key = (w, h, round(cx, 3), round(cy, 3), round(rx, 3), round(ry, 3), round(feather, 3))
    cached = _SUBJECT_RELIGHT_MASK_CACHE.get(key)
    if cached is None:
        qw, qh = max(w // 4, 32), max(h // 4, 32)
        yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
        xn = xx / float(max(qw - 1, 1))
        yn = yy / float(max(qh - 1, 1))
        dy = (yn - cy) / (ry * np.where(yn > cy, 1.35, 1.0))
        dx = (xn - cx) / rx
        dist = np.sqrt(dx * dx + dy * dy)
        t_edge = np.clip((dist - (1.0 - feather * 0.5)) / max(feather * 1.8, 0.08), 0.0, 1.0)
        m_ellipse = cv2.resize(1.0 - smootherstep(t_edge), (w, h), interpolation=cv2.INTER_LINEAR)
        lx = np.clip((0.36 - xn) / 0.22, 0.0, 1.0)
        ly = np.clip((yn - 0.28) / 0.16, 0.0, 1.0) * np.clip((0.88 - yn) / 0.16, 0.0, 1.0)
        m_left = cv2.resize(smootherstep(lx) * smootherstep(ly), (w, h), interpolation=cv2.INTER_LINEAR)
        if len(_SUBJECT_RELIGHT_MASK_CACHE) > 8:
            _SUBJECT_RELIGHT_MASK_CACHE.clear()
        _SUBJECT_RELIGHT_MASK_CACHE[key] = (m_ellipse, m_left)
    else:
        m_ellipse, m_left = cached

    m_subj = None
    if mode in ("ai_subject", "ai", "rembg"):
        try:
            m_subj = _get_ai_subject_mask(
                frame_bgr,
                model_name=str(cfg.get("model", "silueta")),
                stride=int(cfg.get("stride", 1)),
                ema=float(cfg.get("ema", 1.0)),
                erode_px=int(cfg.get("erode_px", 1)),
                feather_sigma=float(cfg.get("feather_sigma", 0.0)),
                frame_idx=frame_idx,
                infer_width=int(cfg.get("infer_width", 320)),
                guided_filter=bool(cfg.get("guided_filter", True)),
                guided_radius=int(cfg.get("guided_radius", 12)),
                guided_eps=float(cfg.get("guided_eps", 1.5e-4)),
            )
        except Exception:
            m_subj = None
    if m_subj is None:
        m_subj = m_ellipse

    # Optional alpha ramp tightens wispy low-alpha haze around moving hair edges
    a_low = float(cfg.get("alpha_low", 0.0) or 0.0)
    a_high = float(cfg.get("alpha_high", 1.0) or 1.0)
    if a_low > 0.001 or a_high < 0.999:
        m_subj = np.clip((m_subj - a_low) / max(a_high - a_low, 0.05), 0.0, 1.0)

    # Fast 1/2-res warm-lamp & skin chroma shield + natural-texture slate background blend
    hw, hh = max(w // 2, 64), max(h // 2, 64)
    sm_c = cv2.resize(frame_bgr, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    sb_h, sg_h, sr_h = sm_c[:, :, 0], sm_c[:, :, 1], sm_c[:, :, 2]
    m_bg_h = 1.0 - cv2.resize(m_subj, (hw, hh), interpolation=cv2.INTER_AREA)
    warm_shield_h = np.zeros((hh, hw), dtype=np.float32)
    if protect_warm_left > 0.01:
        warm_ch = np.clip((sr_h - sb_h - 0.08) / 0.16, 0.0, 1.0) * np.clip((sr_h - 0.18) / 0.18, 0.0, 1.0)
        m_left_h = cv2.resize(m_left, (hw, hh), interpolation=cv2.INTER_AREA)
        warm_shield_h = m_left_h * warm_ch
        m_bg_h = np.clip(m_bg_h * (1.0 - warm_shield_h * protect_warm_left), 0.0, 1.0)
    skin_shield_h = np.zeros((hh, hw), dtype=np.float32)
    protect_skin = float(np.clip(cfg.get("protect_skin", 0.92), 0.0, 1.0))
    if protect_skin > 0.01:
        skin_r = np.clip((sr_h - 0.36) / 0.14, 0.0, 1.0)
        skin_rg = np.clip((sr_h - sg_h - 0.06) / 0.10, 0.0, 1.0)
        skin_gb = np.clip((sg_h - sb_h - 0.02) / 0.08, 0.0, 1.0)
        skin_shield_h = skin_r * skin_rg * skin_gb * protect_skin
        m_bg_h = np.clip(m_bg_h * (1.0 - skin_shield_h), 0.0, 1.0)
    m_bg = cv2.resize(m_bg_h, (w, h), interpolation=cv2.INTER_LINEAR)

    # VFX foreground color decontamination: unmixes warm raw wall bleed inside the thin semi-transparent
    # hair rim band (0.05 < m_subj < 0.95), strictly outside skin & left warm lamp, clamping down only.
    fg_bgr = frame_bgr
    if bool(cfg.get("edge_decontaminate", False)):
        wall_patch = frame_bgr[int(h * 0.04):int(h * 0.16), int(w * 0.76):int(w * 0.94)].astype(np.float32).reshape(-1, 3)
        if wall_patch.size > 0:
            wall_bgr = np.median(wall_patch, axis=0)
            shield_full = cv2.resize(np.maximum(skin_shield_h, warm_shield_h), (w, h), interpolation=cv2.INTER_LINEAR)
            edge_mask = (
                np.clip((0.95 - m_subj) / 0.30, 0.0, 1.0)
                * np.clip(m_subj / 0.05, 0.0, 1.0)
                * (1.0 - shield_full)
            )
            pf = frame_bgr.astype(np.float32)
            a_safe = np.maximum(m_subj, 0.25)[:, :, None]
            fg_decont = np.clip((pf - ((1.0 - m_subj)[:, :, None] * wall_bgr[None, None, :])) / a_safe, 0.0, 255.0)
            fg_clean = np.minimum(pf, fg_decont) * edge_mask[:, :, None] + pf * (1.0 - edge_mask[:, :, None])
            fg_bgr = np.clip(fg_clean, 0, 255).astype(np.uint8)

    # Preserve original background's real color texture & grain while shifting smoothly to cool slate
    bg_lut = _get_slate_bg_lut(bg_darken, bg_tint_str, bg_tint_rgb, pure_tint_only=True)
    gray_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    slate_bgr = cv2.LUT(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), bg_lut)
    # Mix real darkened original wall (1 - bg_tint_str) with slate tint (bg_tint_str) via C++ addWeighted
    bg_bgr = cv2.addWeighted(frame_bgr, (1.0 - bg_darken) * (1.0 - bg_tint_str), slate_bgr, bg_tint_str, 0)
    return fast_blend_bgr(bg_bgr, fg_bgr, m_bg)


def _apply_fast_dehaze(frame_bgr, strength_0_100):
    """Fast 1/8-res dark-channel atmospheric veil removal using in-place / OpenCV math
    to avoid multi-array float32 RAM spikes."""
    s = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    if s < 0.005:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    sw = max(w // 8, 32)
    sh = max(h // 8, 32)
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    dark = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark = cv2.erode(dark, kernel)
    dark_blur = cv2.GaussianBlur(dark, (0, 0), sigmaX=3.0)

    # Atmospheric light estimate (top 2% brightest dark-channel pixels, safely clamped)
    flat_dark = dark_blur.reshape(-1)
    top_k = max(int(flat_dark.size * 0.02), 1)
    idx = np.argpartition(flat_dark, -top_k)[-top_k:]
    atmo = np.clip(np.mean(small.reshape(-1, 3)[idx], axis=0), 160.0, 245.0)
    atmo_scalar = max(float(np.mean(atmo)), 160.0)

    # Compute local veil subtraction and gain at 1/8 res, then upsample (tiny RAM)
    omega = 0.62 * s
    t_small = np.clip(1.0 - omega * (dark_blur.astype(np.float32) / atmo_scalar), 0.38, 1.0)
    inv_t_small = (1.0 / t_small).astype(np.float32)
    # veil = atmo * (1 - 1/t) = -atmo * (1/t - 1), computed as positive subtraction offset
    veil_small = np.clip((inv_t_small - 1.0) * atmo_scalar, 0.0, 120.0).astype(np.uint8)
    veil_full = cv2.resize(veil_small, (w, h), interpolation=cv2.INTER_LINEAR)
    inv_t_u16 = cv2.resize(np.clip(inv_t_small * 256.0, 256.0, 680.0).astype(np.uint16), (w, h), interpolation=cv2.INTER_LINEAR)

    # Safe int32 fixed-point multiply + veil subtract (eliminates uint16 overflow solarization in highlights)
    scaled = (frame_bgr.astype(np.int32) * inv_t_u16[:, :, None].astype(np.int32)) >> 8
    scaled -= veil_full[:, :, None].astype(np.int32)
    out_u8 = np.clip(scaled, 0, 255).astype(np.uint8)
    return cv2.addWeighted(out_u8, 0.85, frame_bgr, 0.15, 0)


def apply_color_adjust(frame_bgr, adjust_cfg, frame_idx=0):
    """Applies cinematic video tone & look adjustments:
    brightness, contrast, saturation, highlights, shadows, clarity, denoise, dehaze,
    temperature, tint, sharpen, 3D .cube LUT, shadow/highlight split-toning,
    optical bloom/halation, radial vignette, and animated 35mm film grain.
    Uses cached LUTs/masks and downscaled local passes for minimal CPU/RAM overhead."""
    if not has_active_color_adjust(adjust_cfg):
        return frame_bgr

    brightness = float(adjust_cfg.get("brightness", 0.0) or 0.0)
    contrast = float(adjust_cfg.get("contrast", 0.0) or 0.0)
    saturation = float(adjust_cfg.get("saturation", 0.0) or 0.0)
    highlights = float(adjust_cfg.get("highlights", 0.0) or 0.0)
    shadows = float(adjust_cfg.get("shadows", 0.0) or 0.0)
    clarity = float(adjust_cfg.get("clarity", 0.0) or 0.0)
    denoise = float(adjust_cfg.get("denoise", 0.0) or 0.0)
    dehaze = float(adjust_cfg.get("dehaze", 0.0) or 0.0)
    temperature = float(adjust_cfg.get("temperature", 0.0) or 0.0)
    tint = float(adjust_cfg.get("tint", 0.0) or 0.0)
    sharpen = float(adjust_cfg.get("sharpen", 0.0) or 0.0)
    bloom = float(adjust_cfg.get("bloom", 0.0) or 0.0)
    halation = float(adjust_cfg.get("halation", 0.0) or 0.0)
    vignette = float(adjust_cfg.get("vignette", 0.0) or 0.0)
    vignette_midpoint = float(adjust_cfg.get("vignette_midpoint", 0.55) or 0.55)
    film_grain = float(adjust_cfg.get("film_grain", 0.0) or 0.0)
    lut_path = adjust_cfg.get("lut_path", None)
    lut_strength = float(adjust_cfg.get("lut_strength", 100.0) if adjust_cfg.get("lut_strength") is not None else 100.0)
    shadow_tint = adjust_cfg.get("shadow_tint", None)
    shadow_tint_strength = float(adjust_cfg["shadow_tint_strength"]) if adjust_cfg.get("shadow_tint_strength") is not None else None
    highlight_tint = adjust_cfg.get("highlight_tint", None)
    highlight_tint_strength = float(adjust_cfg["highlight_tint_strength"]) if adjust_cfg.get("highlight_tint_strength") is not None else None

    out = frame_bgr

    # 1. Optional Dehaze (runs before tone curve so user's contrast/shadows stay predictable)
    if dehaze >= 0.5:
        out = _apply_fast_dehaze(out, dehaze)

    # 1b. Optional White Balance (Temperature: -100 cool/blue .. +100 warm/amber; Tint: -100 green .. +100 magenta)
    if abs(temperature) >= 0.5 or abs(tint) >= 0.5:
        wb_key = ("wb3", round(temperature, 1), round(tint, 1))
        if wb_key not in _PRESET_LUT_CACHE:
            x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            # Smooth midtone-weighted curve preserves pure blacks (0) and pure whites (255)
            t_n = float(np.clip(temperature, -100.0, 100.0)) / 100.0
            g_n = float(np.clip(tint, -100.0, 100.0)) / 100.0
            r_gamma = 1.0 - 0.18 * t_n - 0.08 * g_n
            g_gamma = 1.0 + 0.14 * g_n
            b_gamma = 1.0 + 0.22 * t_n - 0.08 * g_n
            lut_bgr = np.empty((1, 256, 3), dtype=np.uint8)
            lut_bgr[0, :, 0] = np.clip(np.round(np.power(x, max(0.55, b_gamma)) * 255.0), 0, 255).astype(np.uint8)
            lut_bgr[0, :, 1] = np.clip(np.round(np.power(x, max(0.55, g_gamma)) * 255.0), 0, 255).astype(np.uint8)
            lut_bgr[0, :, 2] = np.clip(np.round(np.power(x, max(0.55, r_gamma)) * 255.0), 0, 255).astype(np.uint8)
            _PRESET_LUT_CACHE[wb_key] = lut_bgr
        out = cv2.LUT(out, _PRESET_LUT_CACHE[wb_key])

    # 1c. Optional 3D .cube LUT (film emulation / show LUT with adjustable blend)
    if lut_path and lut_strength >= 0.5:
        out = _apply_cube_lut(out, lut_path, lut_strength)

    # 1c2. Optional Cinema Subject/Background Relight (AI subject matte or Power Window)
    subject_relight = adjust_cfg.get("subject_relight", None)
    if subject_relight:
        out = _apply_subject_relight(out, subject_relight, frame_idx=frame_idx)

    # 1d. Optional Shadow / Highlight Split-Toning (cached 1D 3-channel Hermite LUT)
    split_lut = _get_cached_split_tone_lut(shadow_tint, highlight_tint, shadow_tint_strength, highlight_tint_strength)
    if split_lut is not None:
        out = cv2.LUT(out, split_lut)

    need_ycrcb = (
        abs(brightness) >= 0.5
        or abs(contrast) >= 0.5
        or abs(saturation) >= 0.5
        or abs(highlights) >= 0.5
        or abs(shadows) >= 0.5
        or abs(clarity) >= 0.5
        or denoise >= 0.5
        or sharpen >= 0.5
        or film_grain >= 0.5
    )
    if need_ycrcb:
        ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)

        # 2. Optional Denoise (fast edge-preserving chroma + light luma denoise)
        if denoise >= 0.5:
            dn = float(np.clip(denoise, 0.0, 100.0)) / 100.0
            h, w = y_ch.shape
            # Chroma denoise at 1/2 res removes Sony indoor ISO color noise cleanly & fast
            hw, hh = max(w // 2, 16), max(h // 2, 16)
            k_c = 5 if dn > 0.45 else 3
            cr_sm = cv2.medianBlur(cv2.resize(cr_ch, (hw, hh), interpolation=cv2.INTER_AREA), k_c)
            cb_sm = cv2.medianBlur(cv2.resize(cb_ch, (hw, hh), interpolation=cv2.INTER_AREA), k_c)
            cr_dn = cv2.resize(cr_sm, (w, h), interpolation=cv2.INTER_LINEAR)
            cb_dn = cv2.resize(cb_sm, (w, h), interpolation=cv2.INTER_LINEAR)
            cr_ch = cv2.addWeighted(cr_dn, min(0.85, 0.35 + dn * 0.50), cr_ch, 1.0 - min(0.85, 0.35 + dn * 0.50), 0)
            cb_ch = cv2.addWeighted(cb_dn, min(0.85, 0.35 + dn * 0.50), cb_ch, 1.0 - min(0.85, 0.35 + dn * 0.50), 0)
            # Preserve 100% of native 4K optical luma sharpness for denoise <= 50 (chroma-only);
            # only apply light luma bilateral smoothing when denoise > 50 (extreme low-light ISO).
            if denoise > 50.0:
                dn_l = (denoise - 50.0) / 50.0
                y_dn = cv2.bilateralFilter(y_ch, d=5, sigmaColor=10.0 + dn_l * 24.0, sigmaSpace=5.0)
                luma_alpha = min(0.55, dn_l * 0.55)
                y_ch = cv2.addWeighted(y_dn, luma_alpha, y_ch, 1.0 - luma_alpha, 0)

        # 3. Single-pass cached LUTs for Brightness, Contrast, Highlights, Shadows & Saturation
        need_tone_lut = (
            abs(brightness) >= 0.5
            or abs(contrast) >= 0.5
            or abs(highlights) >= 0.5
            or abs(shadows) >= 0.5
        )
        y_lut, c_lut = _get_cached_tone_luts(brightness, contrast, highlights, shadows, saturation)
        if need_tone_lut:
            y_ch = cv2.LUT(y_ch, y_lut)
        if abs(saturation) >= 0.5:
            cr_ch = cv2.LUT(cr_ch, c_lut)
            cb_ch = cv2.LUT(cb_ch, c_lut)

        # 4. Clarity (midtone-weighted local micro-contrast via 1/4-res Gaussian halo, int16 SIMD)
        if abs(clarity) >= 0.5:
            cl = float(np.clip(clarity, -100.0, 100.0)) / 100.0
            h, w = y_ch.shape
            qw, qh = max(w // 4, 24), max(h // 4, 24)
            y_small = cv2.resize(y_ch, (qw, qh), interpolation=cv2.INTER_AREA)
            y_blur_small = cv2.GaussianBlur(y_small, (0, 0), sigmaX=5.0)
            y_blur = cv2.resize(y_blur_small, (w, h), interpolation=cv2.INTER_LINEAR)
            # Fast int16 unsharp halo weighted by cached midtone LUT (zero float32 full-res arrays!)
            gain_q8 = int(round(cl * 0.55 * 256.0))
            detail = y_ch.astype(np.int16)
            detail -= y_blur
            # Midtone protection: full strength around Y=128, gentle roll-off at pure black/white
            if "mid_w_lut" not in _PRESET_LUT_CACHE:
                mx = np.linspace(0.0, 1.0, 256, dtype=np.float32)
                _PRESET_LUT_CACHE["mid_w_lut"] = np.clip(np.round(np.clip(4.0 * mx * (1.0 - mx), 0.18, 1.0) * 256.0), 1, 256).astype(np.int16)
            mid_w = _PRESET_LUT_CACHE["mid_w_lut"][y_ch]
            delta = (detail * mid_w) >> 8
            delta = (delta * gain_q8) >> 8
            out_y = y_ch.astype(np.int16)
            out_y += delta
            np.clip(out_y, 0, 255, out=out_y)
            y_ch = out_y.astype(np.uint8)

        # 5. Optional subtle optical micro-sharpen on Y only (0..100 -> 0..0.40 unsharp amount, zero color fringing)
        if sharpen >= 0.5:
            sh_amt = float(np.clip(sharpen, 0.0, 100.0)) / 100.0 * 0.40
            y_blur_sh = cv2.GaussianBlur(y_ch, (0, 0), sigmaX=0.85)
            y_ch = cv2.addWeighted(y_ch, 1.0 + sh_amt, y_blur_sh, -sh_amt, 0)

        # 6. Optional organic 35mm luma-only film grain (runs after sharpen so grain stays silky, never oversharpened)
        if film_grain >= 0.5:
            y_ch = _apply_film_grain_y(y_ch, film_grain, frame_idx=frame_idx)

        out = cv2.cvtColor(cv2.merge([y_ch, cr_ch, cb_ch]), cv2.COLOR_YCrCb2BGR)

    # 7. Optional optical bloom (Pro-Mist feel) & subtle 35mm film halation
    if bloom >= 0.5 or halation >= 0.5:
        out = _apply_optical_bloom_halation(out, bloom_0_100=bloom, halation_0_100=halation)

    # 8. Optional radial cinema vignette (darkens bright corners, pulls focus to speaker's face)
    if vignette >= 0.5:
        out = _apply_cinematic_vignette(out, strength_0_100=vignette, midpoint=vignette_midpoint)

    return out


def apply_color_grade(frame_bgr, grade_spec):
    """Applies a fast studio color grade preset or custom grading dictionary to a BGR frame."""
    if not grade_spec or grade_spec == "none":
        return frame_bgr

    if isinstance(grade_spec, str):
        preset = grade_spec.lower().strip()
        cfg = {"preset": preset}
    elif isinstance(grade_spec, dict):
        cfg = grade_spec
        preset = str(cfg.get("preset", "none")).lower().strip()
    else:
        return frame_bgr

    out = frame_bgr
    cached_lut = _get_cached_preset_lut(preset)
    if cached_lut is not None:
        out = cv2.LUT(out, cached_lut)
    elif preset == "vibrant_pop":
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        h_c, s_c, v_c = cv2.split(hsv)
        s_c = cv2.LUT(s_c, _build_channel_lut(gamma=1.18, gain=1.15))
        v_c = cv2.LUT(v_c, _build_channel_lut(gamma=1.03, contrast=1.08))
        out = cv2.cvtColor(cv2.merge([h_c, s_c, v_c]), cv2.COLOR_HSV2BGR)
    elif preset == "bw_noir":
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray = cv2.LUT(gray, _build_channel_lut(gamma=0.98, lift=0.02, gain=1.04, contrast=1.22))
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Optional fine-grained overrides in dict
    exposure = float(cfg.get("exposure", 0.0))
    contrast = float(cfg.get("contrast", 1.0))
    temperature = float(cfg.get("temperature", 0.0))  # -1.0 (cool) .. +1.0 (warm)
    if abs(exposure) > 0.01 or abs(contrast - 1.0) > 0.01 or abs(temperature) > 0.01:
        gain_base = 1.0 + exposure * 0.25
        lut_b = _build_channel_lut(gain=gain_base - temperature * 0.12, contrast=contrast)
        lut_g = _build_channel_lut(gain=gain_base, contrast=contrast)
        lut_r = _build_channel_lut(gain=gain_base + temperature * 0.12, contrast=contrast)
        out = cv2.LUT(out, np.dstack([lut_b, lut_g, lut_r]))

    return out


# ==============================================================================
# CINEMA BLACK & WHITE COLOR FADE ENGINE
# ==============================================================================

_BW_STYLE_LUT_CACHE = {}
BW_STYLES = ("cinema", "neutral", "noir", "silver", "sepia")


def _get_cached_bw_lut(bw_style="cinema", contrast=0.0):
    """Builds and caches a 1D grayscale LUT (and optional 3-channel BGR tint LUT) for cinema B&W fades."""
    style = str(bw_style or "cinema").strip().lower()
    if style not in BW_STYLES:
        style = "cinema"
    c_extra = float(np.clip(float(contrast or 0.0), -50.0, 50.0))
    key = (style, round(c_extra, 1))
    cached = _BW_STYLE_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_BW_STYLE_LUT_CACHE) > 64:
        _BW_STYLE_LUT_CACHE.clear()

    if style == "neutral":
        gamma, lift, gain, base_c = 1.00, 0.00, 1.00, 1.00
    elif style == "noir":
        gamma, lift, gain, base_c = 0.96, 0.01, 1.04, 1.28
    elif style == "silver":
        gamma, lift, gain, base_c = 1.01, 0.015, 1.01, 1.12
    elif style == "sepia":
        gamma, lift, gain, base_c = 1.02, 0.02, 1.00, 1.08
    else:  # "cinema" default: rich photographic monochrome with clean blacks & highlights
        gamma, lift, gain, base_c = 0.99, 0.01, 1.02, 1.10

    eff_c = float(np.clip(base_c + (c_extra / 100.0) * 0.65, 0.55, 1.85))
    y_lut = _build_channel_lut(gamma=gamma, lift=lift, gain=gain, contrast=eff_c)

    tint_lut = None
    if style == "silver":
        # Subtle warm silver-gelatin darkroom paper tone
        tint_lut = np.dstack([
            _build_channel_lut(gamma=0.98, gain=0.96),
            _build_channel_lut(gamma=1.00, gain=0.99),
            _build_channel_lut(gamma=1.02, gain=1.03),
        ])
    elif style == "sepia":
        # Modern understated editorial sepia
        tint_lut = np.dstack([
            _build_channel_lut(gamma=0.92, gain=0.80),
            _build_channel_lut(gamma=0.99, gain=0.94),
            _build_channel_lut(gamma=1.04, gain=1.08),
        ])

    res = (y_lut, tint_lut)
    _BW_STYLE_LUT_CACHE[key] = res
    return res


def _render_bw_frame(frame_bgr, bw_style="cinema", contrast=0.0):
    """Converts a BGR frame to styled cinema monochrome using fast OpenCV SIMD LUTs."""
    y_lut, tint_lut = _get_cached_bw_lut(bw_style=bw_style, contrast=contrast)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.LUT(gray, y_lut)
    bw_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if tint_lut is not None:
        bw_bgr = cv2.LUT(bw_bgr, tint_lut)
    return bw_bgr


def apply_bw_blend(frame_bgr, amount, bw_style="cinema", contrast=0.0, vignette=0.0):
    """Smoothly blends `frame_bgr` toward styled B&W by `amount` in [0.0, 1.0]."""
    amt = float(np.clip(float(amount or 0.0), 0.0, 1.0))
    if amt <= 0.002:
        return frame_bgr
    bw_bgr = _render_bw_frame(frame_bgr, bw_style=bw_style, contrast=contrast)
    out = bw_bgr if amt >= 0.998 else cv2.addWeighted(frame_bgr, 1.0 - amt, bw_bgr, amt, 0)
    vig = float(vignette or 0.0)
    if vig > 0.5:
        out = _apply_cinematic_vignette(out, strength_0_100=vig * amt)
    return out


def parse_bw_fade_config(bw_fade_cfg):
    """Normalizes a per-clip or timeline B&W fade spec (bool, string shorthand, or dict)."""
    if not bw_fade_cfg:
        return None
    if isinstance(bw_fade_cfg, bool):
        return {"mode": "color_to_bw", "bw_style": "cinema", "intensity": 1.0}
    if isinstance(bw_fade_cfg, str):
        s = bw_fade_cfg.strip().lower()
        if not s or s in ("none", "off", "false"):
            return None
        alias = {
            "to_bw": "color_to_bw",
            "color_to_bw": "color_to_bw",
            "fade_to_bw": "color_to_bw",
            "from_bw": "bw_to_color",
            "bw_to_color": "bw_to_color",
            "fade_from_bw": "bw_to_color",
            "in_out": "to_bw_and_back",
            "to_bw_and_back": "to_bw_and_back",
            "pulse": "to_bw_and_back",
            "flashback": "to_bw_and_back",
            "full": "full",
            "bw": "full",
        }
        return {"mode": alias.get(s, "color_to_bw"), "bw_style": "cinema", "intensity": 1.0}
    if isinstance(bw_fade_cfg, dict):
        cfg = dict(bw_fade_cfg)
        raw_mode = str(cfg.get("mode", "color_to_bw") or "color_to_bw").strip().lower()
        alias = {
            "to_bw": "color_to_bw",
            "color_to_bw": "color_to_bw",
            "fade_to_bw": "color_to_bw",
            "from_bw": "bw_to_color",
            "bw_to_color": "bw_to_color",
            "fade_from_bw": "bw_to_color",
            "in_out": "to_bw_and_back",
            "to_bw_and_back": "to_bw_and_back",
            "pulse": "to_bw_and_back",
            "flashback": "to_bw_and_back",
            "full": "full",
            "bw": "full",
        }
        cfg["mode"] = alias.get(raw_mode, "color_to_bw")
        cfg.setdefault("bw_style", "cinema")
        cfg.setdefault("intensity", 1.0)
        return cfg
    return None


def apply_clip_bw_fade(frame_bgr, frame_idx, total_frames, fps, bw_fade_cfg):
    """Applies a per-clip smooth S-curve B&W color fade (`color_to_bw`, `bw_to_color`, `to_bw_and_back`, `full`)."""
    cfg = parse_bw_fade_config(bw_fade_cfg)
    if not cfg:
        return frame_bgr
    fps_f = max(float(fps or 25.0), 1.0)
    clip_dur = max(float(total_frames) / fps_f, 0.04)
    t_local = float(frame_idx) / fps_f
    mode = cfg["mode"]
    intensity = float(np.clip(float(cfg.get("intensity", 1.0)), 0.0, 1.0))
    bw_style = cfg.get("bw_style", "cinema")
    contrast = float(cfg.get("contrast", 0.0) or 0.0)
    vignette = float(cfg.get("vignette", 0.0) or 0.0)

    if mode == "full":
        amt = intensity
    elif mode == "color_to_bw":
        # Fade color -> B&W over the last `fade_sec` (or entire clip if not specified and short)
        fade_s = float(cfg.get("fade_in_sec", cfg.get("duration_sec", min(0.85, clip_dur))) or min(0.85, clip_dur))
        fade_s = max(min(fade_s, clip_dur), 0.04)
        start_at = float(cfg.get("start_sec", max(0.0, clip_dur - fade_s)))
        if t_local <= start_at:
            amt = 0.0
        else:
            amt = intensity * float(smootherstep((t_local - start_at) / fade_s))
    elif mode == "bw_to_color":
        # Start in B&W and bloom smoothly into color over `fade_out_sec`
        fade_s = float(cfg.get("fade_out_sec", cfg.get("duration_sec", min(0.85, clip_dur))) or min(0.85, clip_dur))
        fade_s = max(min(fade_s, clip_dur), 0.04)
        if t_local >= fade_s:
            amt = 0.0
        else:
            amt = intensity * (1.0 - float(smootherstep(t_local / fade_s)))
    else:  # "to_bw_and_back"
        fi = float(cfg.get("fade_in_sec", min(0.55, clip_dur * 0.30)) or min(0.55, clip_dur * 0.30))
        fo = float(cfg.get("fade_out_sec", min(0.55, clip_dur * 0.30)) or min(0.55, clip_dur * 0.30))
        fi = max(min(fi, clip_dur * 0.48), 0.04)
        fo = max(min(fo, clip_dur * 0.48), 0.04)
        if t_local < fi:
            amt = intensity * float(smootherstep(t_local / fi))
        elif t_local > (clip_dur - fo):
            amt = intensity * float(smootherstep(max(clip_dur - t_local, 0.0) / fo))
        else:
            amt = intensity

    return apply_bw_blend(frame_bgr, amt, bw_style=bw_style, contrast=contrast, vignette=vignette)


def apply_color_fades(frame_bgr, t_sec, color_fades):
    """Applies timed timeline-level B&W color fade moments (`color_fades[]`) at timestamp `t_sec`.

    Supported modes per entry:
      - `color_to_bw` (alias `to_bw`): fades smoothly from color to B&W starting at `start_sec`.
        If `end_sec` is omitted (or `hold_after: true`), stays B&W after reaching peak.
        If `fade_out_sec > 0` and `end_sec` is set, fades back to color before `end_sec`.
      - `bw_to_color` (alias `from_bw`): starts in B&W at `start_sec` (and before if `hold_before: true`)
        and smoothly blooms back to full color by `end_sec`.
      - `to_bw_and_back` (aliases `pulse`, `flashback`): fades color -> B&W over `fade_in_sec`,
        holds B&W in the middle, and fades B&W -> color over `fade_out_sec` before `end_sec`.
    """
    if not color_fades:
        return frame_bgr

    best_amt = 0.0
    best_cfg = None

    for raw_cf in color_fades:
        if not isinstance(raw_cf, dict):
            continue
        cfg = parse_bw_fade_config(raw_cf)
        if not cfg:
            continue
        s0 = float(cfg.get("start_sec", 0.0) or 0.0)
        end_raw = cfg.get("end_sec", None)
        s1 = float(end_raw) if end_raw is not None else None
        mode = cfg["mode"]
        intensity = float(np.clip(float(cfg.get("intensity", 1.0)), 0.0, 1.0))
        if intensity <= 0.002:
            continue

        amt = 0.0
        if mode == "full":
            if t_sec >= s0 and (s1 is None or t_sec <= s1):
                amt = intensity
        elif mode == "color_to_bw":
            fo_raw = cfg.get("fade_out_sec", 0.0)
            fo = max(0.0, float(fo_raw or 0.0))
            hold_after = bool(cfg.get("hold_after", fo <= 0.0))
            fi_raw = cfg.get("fade_in_sec", cfg.get("duration_sec", None))
            if fi_raw is not None:
                fi = max(float(fi_raw), 0.04)
            elif s1 is not None and s1 > s0:
                fi = max(s1 - s0, 0.04) if fo <= 0.0 else max(min(0.65, (s1 - s0) * 0.35), 0.04)
            else:
                fi = 0.80

            if t_sec < s0:
                amt = 0.0
            elif s1 is not None and t_sec > s1:
                amt = intensity if (hold_after and fo <= 0.0) else 0.0
            else:
                in_p = float(smootherstep((t_sec - s0) / fi))
                if s1 is not None and fo > 0.0 and t_sec > (s1 - fo):
                    out_p = float(smootherstep(max(s1 - t_sec, 0.0) / fo))
                    amt = intensity * min(in_p, out_p)
                else:
                    amt = intensity * in_p
        elif mode == "bw_to_color":
            hold_before = bool(cfg.get("hold_before", False))
            fo_raw = cfg.get("fade_out_sec", cfg.get("duration_sec", None))
            if s1 is not None and s1 > s0:
                fade_end = s1
                fo = max(float(fo_raw) if fo_raw is not None else (s1 - s0), 0.04)
            else:
                fo = max(float(fo_raw) if fo_raw is not None else 0.80, 0.04)
                fade_end = s0 + fo
            fade_start = max(s0, fade_end - fo)

            if t_sec < s0:
                amt = intensity if hold_before else 0.0
            elif t_sec <= fade_start:
                amt = intensity
            elif t_sec >= fade_end:
                amt = 0.0
            else:
                amt = intensity * (1.0 - float(smootherstep((t_sec - fade_start) / max(fade_end - fade_start, 0.04))))
        else:  # "to_bw_and_back"
            if s1 is None or s1 <= s0:
                continue
            if t_sec < s0 or t_sec > s1:
                continue
            dur = s1 - s0
            fi = float(cfg.get("fade_in_sec", min(0.55, dur * 0.30)) or min(0.55, dur * 0.30))
            fo = float(cfg.get("fade_out_sec", min(0.55, dur * 0.30)) or min(0.55, dur * 0.30))
            fi = max(min(fi, dur * 0.48), 0.04)
            fo = max(min(fo, dur * 0.48), 0.04)
            if t_sec < s0 + fi:
                amt = intensity * float(smootherstep((t_sec - s0) / fi))
            elif t_sec > s1 - fo:
                amt = intensity * float(smootherstep(max(s1 - t_sec, 0.0) / fo))
            else:
                amt = intensity

        if amt > best_amt:
            best_amt = amt
            best_cfg = cfg

    if best_cfg is None or best_amt <= 0.002:
        return frame_bgr

    return apply_bw_blend(
        frame_bgr,
        best_amt,
        bw_style=best_cfg.get("bw_style", "cinema"),
        contrast=float(best_cfg.get("contrast", 0.0) or 0.0),
        vignette=float(best_cfg.get("vignette", 0.0) or 0.0),
    )


# ==============================================================================
# TYPOGRAPHY & ANIMATED TITLES / CAPTIONS ENGINE
# ==============================================================================

def _load_studio_font(size_px, bold=True, family="sans"):
    candidates = get_studio_font_candidates(bold=bold, family=family)
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def _sanitize_font_text(s):
    """Normalizes Romanian diacritics (ă, â, î, ș, ț) and strips astral-plane emoji glyphs
    that standard TrueType fonts render as tofu boxes."""
    if not s:
        return ""
    replacements = {
        "\u015f": "\u0219",  # ş -> ș
        "\u015e": "\u0218",  # Ş -> Ș
        "\u0163": "\u021b",  # ţ -> ț
        "\u0162": "\u021a",  # Ţ -> Ț
    }
    text = str(s)
    for k, v in replacements.items():
        text = text.replace(k, v)
    return "".join(ch for ch in text if ord(ch) < 0x2600 or ch in ("•", "—", "–", "’", "“", "”", "„")).strip()


def build_title_overlay_plate(w, h, overlay_cfg):
    """Pre-renders a crisp high-DPI RGBA overlay plate (rgb_bgr, alpha_f32) for a clip's title/caption."""
    if not overlay_cfg:
        return None
    if isinstance(overlay_cfg, str):
        overlay_cfg = {"text": overlay_cfg, "style": "modern_pill"}

    text = _sanitize_font_text(overlay_cfg.get("text", ""))
    if not text:
        return None
    subtitle = _sanitize_font_text(overlay_cfg.get("subtitle", ""))
    style = str(overlay_cfg.get("style", "modern_pill")).lower().strip()
    position = str(overlay_cfg.get("position", "bottom")).lower().strip()
    category = _sanitize_font_text(overlay_cfg.get("category", "")).upper()
    handle = _sanitize_font_text(overlay_cfg.get("handle", ""))

    pil_rgba = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_rgba)

    scale_ref = min(w, h) / 1080.0
    is_editorial = (style == "editorial_serif")
    font_main = _load_studio_font(max(int(round((50 if is_editorial else 46) * scale_ref)), 22), bold=(not is_editorial), family=("serif" if is_editorial else "sans"))
    font_main_bold = _load_studio_font(max(int(round(50 * scale_ref)), 22), bold=True, family="serif")
    font_sub = _load_studio_font(max(int(round(28 * scale_ref)), 16), bold=False, family="sans")
    font_cat = _load_studio_font(max(int(round(19 * scale_ref)), 12), bold=True, family="sans")

    clean_main = text.replace("**", "")
    bbox_main = draw.textbbox((0, 0), clean_main, font=font_main)
    tw_main = bbox_main[2] - bbox_main[0]
    th_main = bbox_main[3] - bbox_main[1]

    tw_sub, th_sub = 0, 0
    if subtitle:
        bbox_sub = draw.textbbox((0, 0), subtitle, font=font_sub)
        tw_sub = bbox_sub[2] - bbox_sub[0]
        th_sub = bbox_sub[3] - bbox_sub[1]

    cat_h = int(round(36 * scale_ref)) if (is_editorial and category) else 0
    cat_gap = int(round(12 * scale_ref)) if cat_h else 0
    pad_x = int(round(36 * scale_ref))
    pad_y = int(round(22 * scale_ref))
    gap_y = int(round(10 * scale_ref)) if subtitle else 0
    box_w = min(max(tw_main, tw_sub) + pad_x * 2, int(w * 0.90))
    box_h = cat_h + cat_gap + th_main + th_sub + gap_y + pad_y * 2

    if "top" in position:
        y0 = int(h * 0.08)
    elif "center" in position:
        y0 = (h - box_h) // 2
    else:  # bottom safe zone (Reels / Shorts friendly)
        y0 = int(h * 0.78) - box_h // 2

    if "left" in position:
        x0 = int(w * 0.07)
    else:
        x0 = (w - box_w) // 2

    x0 = int(np.clip(x0, 20, max(w - box_w - 20, 20)))
    y0 = int(np.clip(y0, 20, max(h - box_h - 20, 20)))

    if style == "editorial_serif":
        # Warm alabaster paper card matching @alexandra.maria.muresan feed aesthetic
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(round(18 * scale_ref)),
            fill=(247, 245, 240, 236),
            outline=(214, 206, 194, 235),
            width=max(int(round(2 * scale_ref)), 1),
        )
        cur_y = y0 + pad_y
        if category:
            c_bb = draw.textbbox((0, 0), category, font=font_cat)
            cw = (c_bb[2] - c_bb[0]) + int(round(24 * scale_ref))
            ch = cat_h
            cx0 = x0 + (box_w - cw) // 2
            draw.rounded_rectangle([cx0, cur_y, cx0 + cw, cur_y + ch], radius=int(round(6 * scale_ref)), fill=(35, 31, 29, 255))
            draw.text((cx0 + int(round(12 * scale_ref)), cur_y + int(round(7 * scale_ref)) - c_bb[1]), category, font=font_cat, fill=(247, 245, 240, 255))
            cur_y += ch + cat_gap

        # Render optional **accent** segments in bold warm espresso brown (#5C4033)
        import re
        segments = []
        pos_idx = 0
        for m in re.finditer(r"\*\*(.+?)\*\*", text):
            if m.start() > pos_idx:
                segments.append((text[pos_idx:m.start()], False))
            segments.append((m.group(1), True))
            pos_idx = m.end()
        if pos_idx < len(text):
            segments.append((text[pos_idx:], False))
        if not segments:
            segments = [(clean_main, False)]

        seg_widths = []
        total_sw = 0
        for s_txt, is_b in segments:
            f_seg = font_main_bold if is_b else font_main
            sb = draw.textbbox((0, 0), s_txt, font=f_seg)
            sw = sb[2] - sb[0]
            seg_widths.append((s_txt, f_seg, is_b, sw))
            total_sw += sw

        sx = x0 + max((box_w - total_sw) // 2, pad_x // 2)
        ty = cur_y - bbox_main[1]
        for s_txt, f_seg, is_b, sw in seg_widths:
            col = (92, 64, 51, 255) if is_b else (35, 31, 29, 255)
            draw.text((sx, ty), s_txt, font=f_seg, fill=col)
            sx += sw

        if subtitle:
            sub_x = x0 + max((box_w - tw_sub) // 2, pad_x // 2)
            sub_y = cur_y + th_main + gap_y
            draw.text((sub_x, sub_y), subtitle, font=font_sub, fill=(68, 61, 56, 245))

        if handle:
            font_h = _load_studio_font(max(int(round(20 * scale_ref)), 13), bold=False, family="sans")
            draw.text((int(w * 0.05), int(h * 0.94)), handle, font=font_h, fill=(85, 76, 68, 210))

    elif style == "cinematic_lower_third":
        # Sleek dark gradient backdrop + glowing amber/cyan vertical accent bar
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w + int(16 * scale_ref), y0 + box_h],
            radius=int(14 * scale_ref),
            fill=(14, 16, 22, 205),
        )
        bar_w = max(int(round(7 * scale_ref)), 4)
        draw.rounded_rectangle(
            [x0, y0, x0 + bar_w, y0 + box_h],
            radius=2,
            fill=(255, 175, 55, 255),
        )
        tx = x0 + bar_w + pad_x
        ty = y0 + pad_y - bbox_main[1]
        draw.text((tx, ty), text, font=font_main, fill=(255, 255, 255, 255))
        if subtitle:
            draw.text((tx, ty + th_main + gap_y), subtitle, font=font_sub, fill=(195, 205, 220, 240))

    elif style == "tiktok_pop":
        # High-impact bold stroked caption with drop shadow
        tx = x0 + (box_w - tw_main) // 2
        ty = y0 + pad_y - bbox_main[1]
        stroke_w = max(int(round(5 * scale_ref)), 2)
        draw.text((tx + 3, ty + 4), text, font=font_main, fill=(0, 0, 0, 190), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 190))
        draw.text((tx, ty), text, font=font_main, fill=(255, 242, 75, 255), stroke_width=stroke_w, stroke_fill=(15, 15, 18, 255))
        if subtitle:
            sx = x0 + (box_w - tw_sub) // 2
            sy = ty + th_main + gap_y
            draw.text((sx, sy), subtitle, font=font_sub, fill=(255, 255, 255, 255), stroke_width=max(stroke_w - 1, 1), stroke_fill=(15, 15, 18, 240))

    elif style == "minimal_clean":
        tx = x0 + (box_w - tw_main) // 2
        ty = y0 + pad_y - bbox_main[1]
        draw.text((tx + 2, ty + 2), text, font=font_main, fill=(0, 0, 0, 150))
        draw.text((tx, ty), text, font=font_main, fill=(255, 255, 255, 250))
        if subtitle:
            sx = x0 + (box_w - tw_sub) // 2
            sy = ty + th_main + gap_y
            draw.text((sx + 1, sy + 1), subtitle, font=font_sub, fill=(0, 0, 0, 140))
            draw.text((sx, sy), subtitle, font=font_sub, fill=(235, 238, 245, 235))

    else:  # "modern_pill"
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(box_h * 0.42),
            fill=(18, 20, 28, 212),
            outline=(255, 255, 255, 58),
            width=max(int(round(2 * scale_ref)), 1),
        )
        tx = x0 + (box_w - tw_main) // 2
        ty = y0 + pad_y - bbox_main[1]
        draw.text((tx, ty), text, font=font_main, fill=(255, 255, 255, 255))
        if subtitle:
            sx = x0 + (box_w - tw_sub) // 2
            sy = ty + th_main + gap_y
            draw.text((sx, sy), subtitle, font=font_sub, fill=(160, 220, 255, 245))

    rgba = np.array(pil_rgba)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0
    return bgr, alpha_f, (x0 + box_w // 2, y0 + box_h // 2)


def composite_title_on_frame(frame_bgr, plate_tuple, frame_idx, total_frames):
    """Composites a pre-rendered title plate onto `frame_bgr` with smooth entrance/exit animation."""
    if plate_tuple is None:
        return frame_bgr
    t_bgr, t_alpha, (cx, cy) = plate_tuple
    h, w = frame_bgr.shape[:2]

    # Smooth fade/slide in during first 15% of clip, fade out during last 12%
    p = frame_idx / float(max(total_frames - 1, 1))
    in_p = smootherstep(min(p / 0.16, 1.0))
    out_p = smootherstep(min((1.0 - p) / 0.14, 1.0))
    vis = float(in_p * out_p)
    if vis <= 0.01:
        return frame_bgr

    if in_p < 0.999:
        dy = int(round((1.0 - in_p) * 24.0))
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy]], dtype=np.float32)
        w_bgr = cv2.warpAffine(t_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        w_a = cv2.warpAffine(t_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * np.float32(vis)
        return fast_blend_bgr(w_bgr, frame_bgr, w_a)

    return fast_blend_bgr(t_bgr, frame_bgr, t_alpha * np.float32(vis))


# ==============================================================================
# ROMANIAN SUBTITLE ENGINE (INSTAGRAM REELS SAFE-ZONE + KARAOKE WORD HIGHLIGHT)
# ==============================================================================

def _wrap_subtitle_words(words_list, max_chars_per_line=28, max_lines=2):
    """Wraps a list of word strings into up to `max_lines` balanced lines."""
    if not words_list:
        return []
    lines = []
    curr = []
    curr_len = 0
    for idx, w_str in enumerate(words_list):
        add_len = len(w_str) + (1 if curr else 0)
        if curr and (curr_len + add_len > max_chars_per_line) and len(lines) < (max_lines - 1):
            lines.append(curr)
            curr = [(idx, w_str)]
            curr_len = len(w_str)
        else:
            curr.append((idx, w_str))
            curr_len += add_len
    if curr:
        lines.append(curr)
    return lines


def expand_clip_subtitle_cues(clip_cfg, clip_timeline_start_sec, clip_effective_dur_sec):
    """Extracts and auto-chunks Romanian subtitle cues configured directly on a clip (`subtitle_text`,
    `ro_subtitle`, or `subtitles` array) into timeline-aligned subtitle cues."""
    cues = []
    # 1. Explicit array of timed cues relative to the clip
    raw_list = clip_cfg.get("subtitles", None)
    if isinstance(raw_list, list) and len(raw_list) > 0:
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            txt = _sanitize_font_text(item.get("text", ""))
            if not txt:
                continue
            s0 = float(item.get("start_sec", 0.0)) + clip_timeline_start_sec
            s1 = float(item.get("end_sec", clip_effective_dur_sec)) + clip_timeline_start_sec
            cue = {
                "start_sec": round(s0, 3),
                "end_sec": round(min(s1, clip_timeline_start_sec + clip_effective_dur_sec), 3),
                "text": txt,
            }
            if "style" in item:
                cue["style"] = item["style"]
            if "position" in item:
                cue["position"] = item["position"]
            if "words" in item and isinstance(item["words"], list):
                shifted_words = []
                for w_obj in item["words"]:
                    if isinstance(w_obj, dict):
                        nw = dict(w_obj)
                        if "start_sec" in nw:
                            nw["start_sec"] = round(float(nw["start_sec"]) + clip_timeline_start_sec, 3)
                        if "end_sec" in nw:
                            nw["end_sec"] = round(float(nw["end_sec"]) + clip_timeline_start_sec, 3)
                        shifted_words.append(nw)
                cue["words"] = shifted_words
            cues.append(cue)
        return cues

    # 2. Simple string (`subtitle_text` or `ro_subtitle`) auto-chunked across the clip duration
    raw_text = clip_cfg.get("subtitle_text") or clip_cfg.get("ro_subtitle") or ""
    if isinstance(raw_text, str):
        raw_text = _sanitize_font_text(raw_text)
    if not raw_text:
        return cues

    # Split into natural phrases if longer than ~42 chars or multiple sentences
    import re
    parts = [p.strip() for p in re.split(r"(?<=[.!?…;])\s+|\s*\|\s*|\n+", raw_text) if p.strip()]
    chunks = []
    for p in parts:
        words = p.split()
        if len(words) <= 8 and len(p) <= 44:
            chunks.append(p)
        else:
            for i in range(0, len(words), 6):
                chunks.append(" ".join(words[i : i + 6]))

    if not chunks:
        return cues

    total_words = max(sum(len(c.split()) for c in chunks), 1)
    usable_dur = max(clip_effective_dur_sec - 0.16, 0.4)
    cursor_sec = clip_timeline_start_sec + 0.08
    clip_sub_style = clip_cfg.get("subtitle_style", None)

    for c_idx, chunk in enumerate(chunks):
        w_count = max(len(chunk.split()), 1)
        seg_dur = usable_dur * (w_count / float(total_words))
        if c_idx == len(chunks) - 1:
            end_s = clip_timeline_start_sec + clip_effective_dur_sec - 0.06
        else:
            end_s = cursor_sec + seg_dur
        cue = {
            "start_sec": round(cursor_sec, 3),
            "end_sec": round(max(end_s, cursor_sec + 0.35), 3),
            "text": chunk,
        }
        if clip_sub_style:
            cue["style"] = clip_sub_style
        cues.append(cue)
        cursor_sec = end_s + 0.03

    return cues


SUBTITLE_FONTS = {
    k: (resolve_font_path(k) or "")
    for k in ("bahnschrift", "segoe", "segoe_bold", "georgia", "georgia_bold", "calibri", "candara", "arial")
}


def _parse_hex_rgba(hex_str, fallback=(250, 249, 246, 255)):
    if not hex_str or not isinstance(hex_str, str):
        return fallback
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
    except Exception:
        return fallback


def build_subtitle_plate(
    w,
    h,
    text,
    style="clean_minimal",
    position="bottom",
    active_word_idx=None,
    highlight_words=None,
    y_pct=None,
    font_name=None,
    text_color=None,
    font_size_base=None,
    max_lines_override=None,
    reveal_chars=None,
    show_cursor=False,
):
    """Renders and caches a crisp RGBA subtitle plate (bgr, alpha_f32) with full Romanian diacritics
    positioned inside the Instagram Reels Safe Zone (or exact y_pct 10..90)."""
    clean_text = _sanitize_font_text(text)
    if not clean_text:
        return None

    style = str(style or "clean_minimal").lower().strip()
    position = str(position or "bottom").lower().strip()
    y_pct_val = float(np.clip(float(y_pct), 8.0, 92.0)) if y_pct is not None else None
    font_key = str(font_name or "").lower().strip() or None
    color_key = str(text_color or "").strip() or None
    size_val = int(np.clip(int(font_size_base), 22, 120)) if font_size_base is not None else None
    hl_tuple = tuple(sorted(str(x).lower().strip(".,!?") for x in (highlight_words or [])))
    ml_val = int(max_lines_override) if max_lines_override is not None else None
    rc_val = int(reveal_chars) if reveal_chars is not None else None
    sc_val = bool(show_cursor) if rc_val is not None else False
    cache_key = (w, h, clean_text, style, position, active_word_idx, hl_tuple, y_pct_val, font_key, color_key, size_val, ml_val, rc_val, sc_val)
    cached = _plate_cache_get(cache_key)
    if cached is not None:
        return cached

    pil_rgba = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_rgba)

    scale_ref = min(w, h) / 1080.0
    is_ed_sub = (style == "editorial_warm")
    is_clean_min = (style == "clean_minimal")
    base_px = size_val if size_val is not None else (46 if is_clean_min else 44)
    font_size = max(int(round(base_px * scale_ref)), 18)

    font = None
    resolved_fp = resolve_font_path(font_key) if font_key else None
    if resolved_fp and os.path.exists(resolved_fp):
        try:
            font = ImageFont.truetype(resolved_fp, font_size)
        except Exception:
            font = None
    if font is None and is_clean_min:
        for fk in ("bahnschrift", "segoe", "calibri", "arial"):
            fp = resolve_font_path(fk)
            if fp and os.path.exists(fp):
                try:
                    font = ImageFont.truetype(fp, font_size)
                    break
                except Exception:
                    pass
    if font is None:
        font = _load_studio_font(font_size, bold=(not is_ed_sub and not is_clean_min), family=("serif" if is_ed_sub else "sans"))
    font_ed_bold = _load_studio_font(font_size, bold=True, family="serif") if is_ed_sub else font
    custom_rgba = _parse_hex_rgba(color_key, fallback=None) if color_key else None

    is_tall_reel = (h / float(max(w, 1))) >= 1.5
    if "\n" in clean_text:
        lines = []
        w_idx = 0
        for raw_ln in clean_text.splitlines():
            ln_words = raw_ln.strip().split()
            if ln_words:
                lines.append([(w_idx + i, w_s) for i, w_s in enumerate(ln_words)])
                w_idx += len(ln_words)
    else:
        words_raw = clean_text.split()
        if ml_val == 1:
            max_chars = 999
            max_lines = 1
        elif base_px >= 70 and is_tall_reel:
            max_chars = 19
            max_lines = ml_val if ml_val else 3
        else:
            max_chars = 24 if is_tall_reel else (30 if w <= h else 42)
            max_lines = ml_val if ml_val else 2
        lines = _wrap_subtitle_words(words_raw, max_chars_per_line=max_chars, max_lines=max_lines)
    if not lines:
        return None

    space_bbox = draw.textbbox((0, 0), " ", font=font)
    space_w = max(space_bbox[2] - space_bbox[0], int(round(12 * scale_ref)))

    line_metrics = []
    max_line_w = 0
    total_text_h = 0
    line_gap = int(round((18 if base_px >= 70 else 10) * scale_ref))

    for ln in lines:
        ln_str = " ".join(w_str for _, w_str in ln)
        bb = draw.textbbox((0, 0), ln_str, font=font)
        lh = bb[3] - bb[1]
        if style in ("cinema_yellow", "minimal_outline", "clean_minimal") or len(ln) <= 1:
            lw = bb[2] - bb[0]
        else:
            # Sum exact word widths + space_w so word-by-word rendering stays symmetrically centered
            word_ws = []
            for _, w_str in ln:
                w_bb = draw.textbbox((0, 0), w_str, font=font)
                word_ws.append(w_bb[2] - w_bb[0])
            lw = sum(word_ws) + space_w * max(len(word_ws) - 1, 0)
        line_metrics.append((ln, lw, lh, bb[1]))
        max_line_w = max(max_line_w, lw)
        total_text_h += lh

    total_text_h += line_gap * max(len(lines) - 1, 0)
    pad_x = int(round(32 * scale_ref))
    pad_y = int(round(20 * scale_ref))
    max_box_w = int(w * (0.82 if is_tall_reel else 0.90))
    # Auto-shrink font size for 1-line subtitles that would overflow pill/frame edges
    if ml_val == 1 and max_line_w > (max_box_w - pad_x * 2) and font_size > 18:
        shrink_ratio = max(0.55, (max_box_w - pad_x * 2) / float(max(max_line_w, 1)) * 0.96)
        new_fs = max(18, int(round(font_size * shrink_ratio)))
        if new_fs < font_size:
            font_size = new_fs
            if resolved_fp and os.path.exists(resolved_fp):
                try:
                    font = ImageFont.truetype(resolved_fp, font_size)
                except Exception:
                    font = _load_studio_font(font_size, bold=(not is_ed_sub and not is_clean_min), family=("serif" if is_ed_sub else "sans"))
            else:
                font = _load_studio_font(font_size, bold=(not is_ed_sub and not is_clean_min), family=("serif" if is_ed_sub else "sans"))
            font_ed_bold = _load_studio_font(font_size, bold=True, family="serif") if is_ed_sub else font
            line_metrics = []
            max_line_w = 0
            total_text_h = 0
            for ln in lines:
                ln_str = " ".join(w_str for _, w_str in ln)
                bb = draw.textbbox((0, 0), ln_str, font=font)
                lw = bb[2] - bb[0]
                lh = bb[3] - bb[1]
                line_metrics.append((ln, lw, lh, bb[1]))
                max_line_w = max(max_line_w, lw)
                total_text_h += lh
            total_text_h += line_gap * max(len(lines) - 1, 0)
    box_w = min(max_line_w + pad_x * 2, max_box_w)
    box_h = total_text_h + pad_y * 2

    if y_pct_val is not None:
        y0 = int(h * (y_pct_val / 100.0)) - box_h // 2
    elif "top" in position:
        y0 = int(h * 0.12)
    elif "center" in position:
        y0 = (h - box_h) // 2
    else:
        # Instagram Reels Safe Zone (74% height) vs Feed Post / Landscape (83% height)
        safe_y_ratio = 0.74 if is_tall_reel else 0.83
        y0 = int(h * safe_y_ratio) - box_h // 2

    x0 = (w - box_w) // 2
    x0 = int(np.clip(x0, 20, max(w - box_w - 20, 20)))
    y0 = int(np.clip(y0, 20, max(h - box_h - 20, 20)))

    # Draw backdrop pill for styles that use a pill container
    if style == "editorial_warm":
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(round(20 * scale_ref)),
            fill=(247, 245, 240, 234),
            outline=(212, 203, 190, 225),
            width=max(int(round(1.5 * scale_ref)), 1),
        )
    elif style in ("instagram_clean", "reel_karaoke"):
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(round(22 * scale_ref)),
            fill=(12, 14, 22, 210 if style == "instagram_clean" else 185),
            outline=(255, 255, 255, 52),
            width=max(int(round(1.5 * scale_ref)), 1),
        )

    stroke_w = max(int(round(4 * scale_ref)), 2)
    cur_y = y0 + pad_y
    rem_chars = rc_val
    cursor_drawn = False
    clean_min_items = [] if style == "clean_minimal" else None

    for line_idx, (ln, lw, lh, y_off) in enumerate(line_metrics):
        cur_x = (w - lw) // 2
        draw_y = cur_y - y_off

        if style == "cinema_yellow":
            ln_str = " ".join(w_str for _, w_str in ln)
            draw.text((cur_x + 2, draw_y + 3), ln_str, font=font, fill=(0, 0, 0, 200), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200))
            draw.text((cur_x, draw_y), ln_str, font=font, fill=(custom_rgba or (255, 232, 66, 255)), stroke_width=stroke_w, stroke_fill=(12, 12, 16, 255))
        elif style == "clean_minimal":
            ln_str = " ".join(w_str for _, w_str in ln)
            draw_cursor_here = False
            if rem_chars is not None:
                if rem_chars <= 0:
                    cur_y += lh + line_gap
                    continue
                if rem_chars < len(ln_str):
                    ln_str = ln_str[:rem_chars]
                    rem_chars = 0
                    draw_cursor_here = sc_val and (not cursor_drawn)
                else:
                    rem_chars -= len(ln_str) + 1
                    if rem_chars <= 0 or line_idx == len(line_metrics) - 1:
                        draw_cursor_here = sc_val and (not cursor_drawn)
            clean_min_items.append((cur_x, draw_y, cur_y, lh, ln_str, draw_cursor_here))
            if draw_cursor_here:
                cursor_drawn = True
        elif style == "minimal_outline":
            ln_str = " ".join(w_str for _, w_str in ln)
            draw.text((cur_x + 2, draw_y + 3), ln_str, font=font, fill=(0, 0, 0, 185), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 185))
            draw.text((cur_x, draw_y), ln_str, font=font, fill=(custom_rgba or (255, 255, 255, 255)), stroke_width=stroke_w, stroke_fill=(15, 16, 20, 255))
        else:
            # Word-by-word rendering for editorial_warm, instagram_clean, reel_karaoke, tiktok_pop
            wx = cur_x
            for w_idx, w_str in ln:
                clean_tok = w_str.lower().strip(".,!?;:\"'„”")
                is_active = (active_word_idx is not None and w_idx == active_word_idx) or (clean_tok in hl_tuple)

                if style == "editorial_warm":
                    fill_c = (92, 64, 51, 255) if is_active else (35, 31, 29, 255)
                    f_w = font_ed_bold if is_active else font
                    draw.text((wx, draw_y), w_str, font=f_w, fill=fill_c)
                elif style == "tiktok_pop":
                    fill_c = (255, 238, 55, 255) if is_active else (255, 255, 255, 255)
                    draw.text((wx + 2, draw_y + 3), w_str, font=font, fill=(0, 0, 0, 200), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200))
                    draw.text((wx, draw_y), w_str, font=font, fill=fill_c, stroke_width=stroke_w, stroke_fill=(14, 14, 18, 255))
                elif style == "reel_karaoke":
                    if is_active:
                        w_bb = draw.textbbox((0, 0), w_str, font=font)
                        ww = w_bb[2] - w_bb[0]
                        pad_hl = max(int(round(6 * scale_ref)), 3)
                        draw.rounded_rectangle(
                            [wx - pad_hl, cur_y - pad_hl // 2, wx + ww + pad_hl, cur_y + lh + pad_hl // 2],
                            radius=int(round(8 * scale_ref)),
                            fill=(99, 102, 241, 235),
                        )
                        draw.text((wx, draw_y), w_str, font=font, fill=(255, 248, 90, 255))
                    else:
                        draw.text((wx, draw_y), w_str, font=font, fill=(255, 255, 255, 245))
                else:  # instagram_clean
                    fill_c = (255, 236, 85, 255) if is_active else (custom_rgba or (255, 255, 255, 255))
                    draw.text((wx, draw_y), w_str, font=font, fill=fill_c)

                w_bb = draw.textbbox((0, 0), w_str, font=font)
                wx += (w_bb[2] - w_bb[0]) + space_w

        cur_y += lh + line_gap

    if clean_min_items:
        sh_off = max(int(round(3 * scale_ref)), 2)
        blur_r = max(int(round(7 * scale_ref)), 3)
        pad_sh = blur_r * 3 + sh_off + 12
        text_left = min(x0, (w - max_line_w) // 2)
        text_right = max(x0 + box_w, (w + max_line_w) // 2)
        rx0 = max(0, text_left - pad_sh)
        ry0 = max(0, y0 - pad_sh)
        rx1 = min(w, text_right + pad_sh)
        ry1 = min(h, y0 + box_h + pad_sh)
        roi_w, roi_h = max(1, rx1 - rx0), max(1, ry1 - ry0)
        sh_roi = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
        sh_draw = ImageDraw.Draw(sh_roi)
        for cur_x, draw_y, _, _, ln_str, _ in clean_min_items:
            sh_draw.text((cur_x - rx0, draw_y - ry0 + sh_off), ln_str, font=font, fill=(0, 0, 0, 210))
        sh_roi = sh_roi.filter(ImageFilter.GaussianBlur(radius=blur_r))
        pil_rgba.alpha_composite(sh_roi, (rx0, ry0))
        draw = ImageDraw.Draw(pil_rgba)
        txt_col = (custom_rgba or (250, 249, 246, 255))
        for cur_x, draw_y, item_cur_y, lh, ln_str, draw_cursor_here in clean_min_items:
            draw.text((cur_x, draw_y), ln_str, font=font, fill=txt_col)
            if draw_cursor_here:
                p_bb = draw.textbbox((cur_x, draw_y), ln_str, font=font) if ln_str else (cur_x, item_cur_y, cur_x, item_cur_y + lh)
                cx_bar = p_bb[2] + max(int(round(5 * scale_ref)), 3)
                cw_bar = max(int(round(4 * scale_ref)), 2)
                cy0_bar = item_cur_y + int(round(lh * 0.06))
                cy1_bar = item_cur_y + int(round(lh * 0.96))
                draw.rectangle([cx_bar, cy0_bar, cx_bar + cw_bar, cy1_bar], fill=txt_col)

    rgba = np.array(pil_rgba)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0
    res_tuple = (bgr, alpha_f)
    _plate_cache_put(cache_key, res_tuple)
    return res_tuple


_FACE_CASCADE = None


def detect_face_center_norm(frame_bgr, fallback_xy=(0.5, 0.38)):
    """Detects the primary face center as normalized (fx, fy) in [0..1] for 1.3x emphasis zoom.
    Prefers YuNet ONNX when cached, falling back cleanly to OpenCV Haar Cascade."""
    global _FACE_CASCADE
    try:
        from auto_reframe import _create_yunet_detector, detect_primary_face_norm
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 320.0 / float(max(w, h, 1)))
        sw, sh = max(int(round(w * scale)), 64), max(int(round(h * scale)), 64)
        det = _create_yunet_detector(sw, sh, allow_download=False)
        if det is not None:
            small = frame_bgr if (sw == w and sh == h) else cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            xy = detect_primary_face_norm(small, yunet_detector=det, headroom_y_offset=0.0)
            if xy is not None:
                return (round(float(np.clip(xy[0], 0.15, 0.85)), 3), round(float(np.clip(xy[1], 0.15, 0.85)), 3))
    except Exception:
        pass
    try:
        if _FACE_CASCADE is None:
            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(xml_path):
                _FACE_CASCADE = cv2.CascadeClassifier(xml_path)
        if _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
            h, w = frame_bgr.shape[:2]
            scale = 480.0 / float(max(w, h))
            sw, sh = max(int(w * scale), 64), max(int(h * scale), 64)
            gray = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
            if len(faces) > 0:
                # Pick largest face
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                fx = float(np.clip((x + fw * 0.5) / float(sw), 0.15, 0.85))
                fy = float(np.clip((y + fh * 0.45) / float(sh), 0.15, 0.85))
                return (round(fx, 3), round(fy, 3))
    except Exception:
        pass
    return (float(fallback_xy[0]), float(fallback_xy[1]))


def radial_blur(img, strength=0.08, steps=7):
    """Applies radial zoom blur around center (subtle 180-deg motion blur during eased_zoom ramps)."""
    if strength <= 0.002:
        return img
    h, w = img.shape[:2]
    acc = np.zeros((h, w, 3), dtype=np.uint16)
    for s in range(steps):
        z = 1.0 + strength * (s / float(steps))
        M = np.array([[z, 0, (w / 2.0) * (1 - z)], [0, z, (h / 2.0) * (1 - z)]], dtype=np.float32)
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.uint16)
    return (acc // steps).astype(np.uint8)


def _warp_subpixel_zoom(frame_bgr, scale, focus_xy=(0.5, 0.42), blur_strength=0.0):
    """Sub-pixel floating-point Lanczos4 zoom centered on `focus_xy` with optional 180-deg radial motion blur."""
    if scale <= 1.001 and blur_strength <= 0.002:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    fx = float(np.clip(float(focus_xy[0]), 0.10, 0.90))
    fy = float(np.clip(float(focus_xy[1]), 0.10, 0.90))
    cx = fx * w
    cy = fy * h
    # Center focus_xy toward frame center (w/2, h/2), clamped strictly inside bounds so zero black edges appear
    tx = (w * 0.5) - (scale * cx)
    ty = (h * 0.5) - (scale * cy)
    min_tx = w * (1.0 - scale)
    min_ty = h * (1.0 - scale)
    tx = float(np.clip(tx, min_tx, 0.0))
    ty = float(np.clip(ty, min_ty, 0.0))
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    zoomed = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    if blur_strength > 0.003:
        zoomed = radial_blur(zoomed, strength=float(min(blur_strength, 0.075)), steps=5)
    return zoomed


def apply_zoom_moments(frame_bgr, t_sec, zoom_moments, default_focus_xy=(0.5, 0.38)):
    """Applies MKBHD-style smooth eased zoom-ins (or instant punch-ins) at timestamp `t_sec`.
    Uses sub-pixel Lanczos4 warping + velocity-driven 180-deg radial motion blur during ramps."""
    if not zoom_moments:
        return frame_bgr

    active = None
    for zm in zoom_moments:
        s0 = float(zm.get("start_sec", 0.0))
        s1 = float(zm.get("end_sec", 0.0))
        if s0 <= t_sec <= s1 and s1 > s0:
            active = zm
            break
    if active is None:
        return frame_bgr

    target_scale = float(np.clip(float(active.get("scale", 1.25)), 1.0, 2.2))
    if target_scale <= 1.005:
        return frame_bgr

    mode = str(active.get("mode", "smooth")).lower().strip()
    use_mb = bool(active.get("motion_blur", True))
    s0 = float(active["start_sec"])
    s1 = float(active["end_sec"])
    vel = 0.0
    if mode == "cut":
        cur_scale = target_scale
    elif mode == "push_in":
        u = np.clip((t_sec - s0) / max(s1 - s0, 1e-3), 0.0, 1.0)
        p = smootherstep(u)
        vel = (30.0 * (u ** 2) * ((1.0 - u) ** 2)) * (target_scale - 1.0) / max(s1 - s0, 0.15)
        cur_scale = 1.0 + (target_scale - 1.0) * p
    else:
        req_ramp = float(active.get("ramp_sec", 0.42))
        ramp = min(req_ramp, (s1 - s0) * 0.45)
        if ramp > 1e-3 and (t_sec - s0) < ramp:
            u = (t_sec - s0) / ramp
            p = smootherstep(u)
            # Derivative of smootherstep: 30 * u^2 * (1 - u)^2 (peaks at 1.875 at u=0.5)
            vel = (30.0 * (u ** 2) * ((1.0 - u) ** 2)) * (target_scale - 1.0) / max(ramp, 0.15)
        elif ramp > 1e-3 and (s1 - t_sec) < ramp:
            u = (s1 - t_sec) / ramp
            p = smootherstep(u)
            vel = (30.0 * (u ** 2) * ((1.0 - u) ** 2)) * (target_scale - 1.0) / max(ramp, 0.15)
        else:
            p = 1.0
        cur_scale = 1.0 + (target_scale - 1.0) * p

    if cur_scale <= 1.002:
        return frame_bgr

    fxy = active.get("focus_xy") or default_focus_xy
    blur_str = (vel * 0.035) if (use_mb and mode != "cut") else 0.0
    return _warp_subpixel_zoom(frame_bgr, cur_scale, focus_xy=fxy, blur_strength=blur_str)


def apply_eased_zoom_frame(frame_bgr, frame_idx, total_frames, eased_zoom_cfg, crop_scale=1.0, default_focus_xy=(0.5, 0.42)):
    """Applies per-clip multi-focal-length `crop_scale` and/or MKBHD-style `eased_zoom` with 180-deg motion blur."""
    base_scale = float(np.clip(float(crop_scale or 1.0), 1.0, 2.2))
    if not eased_zoom_cfg:
        if base_scale <= 1.002:
            return frame_bgr
        return _warp_subpixel_zoom(frame_bgr, base_scale, focus_xy=default_focus_xy, blur_strength=0.0)

    if isinstance(eased_zoom_cfg, str):
        preset = eased_zoom_cfg.strip().lower()
        if preset == "push_in":
            cfg = {"from_scale": base_scale, "to_scale": base_scale * 1.15, "ease": "in_out", "motion_blur": True}
        elif preset == "pull_out":
            cfg = {"from_scale": base_scale * 1.15, "to_scale": base_scale, "ease": "in_out", "motion_blur": True}
        elif preset == "snap_in":
            cfg = {"from_scale": base_scale, "to_scale": base_scale * 1.22, "ease": "snap_in", "ramp_pct": 0.28, "motion_blur": True}
        else:
            return _warp_subpixel_zoom(frame_bgr, base_scale, focus_xy=default_focus_xy, blur_strength=0.0)
    elif isinstance(eased_zoom_cfg, dict):
        cfg = eased_zoom_cfg
    else:
        return _warp_subpixel_zoom(frame_bgr, base_scale, focus_xy=default_focus_xy, blur_strength=0.0)

    s_from = float(np.clip(float(cfg.get("from_scale", base_scale)), 1.0, 2.2))
    s_to = float(np.clip(float(cfg.get("to_scale", base_scale * 1.15)), 1.0, 2.2))
    ease_mode = str(cfg.get("ease", "in_out")).lower().strip()
    use_mb = bool(cfg.get("motion_blur", True))
    fxy = cfg.get("focus_xy") or default_focus_xy

    u = frame_idx / float(max(total_frames - 1, 1))
    vel = 0.0
    if ease_mode == "snap_in":
        ramp_pct = float(np.clip(float(cfg.get("ramp_pct", 0.28)), 0.08, 0.9))
        if u < ramp_pct:
            ur = u / ramp_pct
            p = smootherstep(ur)
            vel = (30.0 * (ur ** 2) * ((1.0 - ur) ** 2)) * abs(s_to - s_from) / max(ramp_pct, 0.1)
        else:
            p = 1.0
    else:
        p = smootherstep(u)
        vel = (30.0 * (u ** 2) * ((1.0 - u) ** 2)) * abs(s_to - s_from)

    cur_scale = s_from + (s_to - s_from) * p
    blur_str = (vel * 0.025) if use_mb else 0.0
    return _warp_subpixel_zoom(frame_bgr, cur_scale, focus_xy=fxy, blur_strength=blur_str)


def build_speed_ramp_mapping(src_frames, src_fps, target_fps, speed_ramp_cfg):
    """Computes a smooth list of (src_frame_float, inst_speed) pairs mapping output frames
    at `target_fps` onto native `src_frames` at `src_fps` using a smootherstep speed curve."""
    if src_frames < 2:
        return [(0.0, 1.0)]
    src_fps = max(float(src_fps or 25.0), 1.0)
    target_fps = max(float(target_fps or 25.0), 1.0)
    slow_floor = 0.5 if src_fps >= 45.0 else 0.75

    if isinstance(speed_ramp_cfg, str):
        p = speed_ramp_cfg.strip().lower()
        if p == "snap_in":
            knots = [
                (0.0, 2.5),
                (0.32, 2.5),
                (0.55, slow_floor),
                (1.0, slow_floor),
            ]
        elif p == "snap_out":
            knots = [
                (0.0, slow_floor),
                (0.50, slow_floor),
                (0.75, 2.6),
                (1.0, 2.6),
            ]
        else:  # "ramp_mid"
            knots = [
                (0.0, 1.0),
                (0.22, 1.0),
                (0.42, 2.6),
                (0.62, 2.6),
                (0.80, slow_floor),
                (1.0, slow_floor),
            ]
    elif isinstance(speed_ramp_cfg, list) and len(speed_ramp_cfg) >= 2:
        knots = sorted(
            [(float(np.clip(k.get("at_pct", 0.0), 0.0, 1.0)), float(np.clip(k.get("speed", 1.0), 0.25, 6.0))) for k in speed_ramp_cfg],
            key=lambda x: x[0],
        )
        if knots[0][0] > 0.0:
            knots.insert(0, (0.0, knots[0][1]))
        if knots[-1][0] < 1.0:
            knots.append((1.0, knots[-1][1]))
    else:
        return [(i * (src_fps / target_fps), 1.0) for i in range(max(int(round(src_frames * target_fps / src_fps)), 1))]

    def _speed_at(u):
        for i in range(len(knots) - 1):
            u0, v0 = knots[i]
            u1, v1 = knots[i + 1]
            if u <= u1 or i == len(knots) - 2:
                span = max(u1 - u0, 1e-6)
                t = smootherstep(float(np.clip((u - u0) / span, 0.0, 1.0)))
                return v0 + (v1 - v0) * t
        return knots[-1][1]

    # Integrate source frame progression at output frame ticks (1 / target_fps)
    mapping = []
    src_pos = 0.0
    max_src = float(src_frames - 1)
    dt_ratio = src_fps / target_fps
    max_out_frames = int(src_frames * 5)
    while src_pos <= max_src and len(mapping) < max_out_frames:
        u = src_pos / max(max_src, 1.0)
        spd = _speed_at(u)
        mapping.append((src_pos, spd))
        src_pos += spd * dt_ratio
    if not mapping:
        mapping.append((0.0, 1.0))
    return mapping


PICTURE_LAYOUT_PRESETS = {
    "top_card": {
        "x_pct": 50.0,
        "y_pct": 24.0,
        "width_pct": 78.0,
        "max_height_pct": 38.0,
        "corner_radius": 24,
        "frame_style": "card",
        "animation": "pop_in",
    },
    "center_showcase": {
        "x_pct": 50.0,
        "y_pct": 46.0,
        "width_pct": 84.0,
        "max_height_pct": 56.0,
        "corner_radius": 24,
        "frame_style": "border",
        "border_px": 6,
        "border_color": "#FFFFFF",
        "dim_background": 0.35,
        "animation": "pop_in",
    },
    "pip_top_right": {
        "x_pct": 73.0,
        "y_pct": 20.0,
        "width_pct": 42.0,
        "max_height_pct": 28.0,
        "corner_radius": 20,
        "frame_style": "border",
        "border_px": 4,
        "border_color": "#FFFFFF",
        "animation": "pop_in",
    },
    "pip_top_left": {
        "x_pct": 27.0,
        "y_pct": 20.0,
        "width_pct": 42.0,
        "max_height_pct": 28.0,
        "corner_radius": 20,
        "frame_style": "border",
        "border_px": 4,
        "border_color": "#FFFFFF",
        "animation": "pop_in",
    },
    "pip_bottom_right": {
        "x_pct": 73.0,
        "y_pct": 76.0,
        "width_pct": 42.0,
        "max_height_pct": 28.0,
        "corner_radius": 20,
        "frame_style": "border",
        "border_px": 4,
        "border_color": "#FFFFFF",
        "animation": "pop_in",
    },
    "pip_bottom_left": {
        "x_pct": 27.0,
        "y_pct": 76.0,
        "width_pct": 42.0,
        "max_height_pct": 28.0,
        "corner_radius": 20,
        "frame_style": "border",
        "border_px": 4,
        "border_color": "#FFFFFF",
        "animation": "pop_in",
    },
    "split_top": {
        "x_pct": 50.0,
        "y_pct": 25.0,
        "width_pct": 100.0,
        "max_height_pct": 46.0,
        "corner_radius": 0,
        "fit_mode": "cover",
        "frame_style": "clean",
        "shadow": False,
        "animation": "slide_down",
    },
    "polaroid": {
        "x_pct": 50.0,
        "y_pct": 34.0,
        "width_pct": 68.0,
        "max_height_pct": 48.0,
        "corner_radius": 8,
        "frame_style": "polaroid",
        "tilt_deg": -2.5,
        "animation": "pop_in",
    },
    "fullscreen": {
        "x_pct": 50.0,
        "y_pct": 50.0,
        "width_pct": 94.0,
        "max_height_pct": 82.0,
        "corner_radius": 18,
        "frame_style": "card",
        "dim_background": 0.55,
        "animation": "fade",
    },
}


def _parse_aspect_ratio_val(ar_spec):
    """Parses aspect ratio string like '4:5', '16:9', '1:1' or float into width/height float."""
    if ar_spec is None:
        return None
    if isinstance(ar_spec, (int, float)):
        val = float(ar_spec)
        return val if val > 0.1 else None
    s = str(ar_spec).strip()
    if not s:
        return None
    if ":" in s:
        parts = s.split(":", 1)
        try:
            a, b = float(parts[0]), float(parts[1])
            if a > 0 and b > 0:
                return a / b
        except ValueError:
            return None
    try:
        val = float(s)
        return val if val > 0.1 else None
    except ValueError:
        return None


def _safe_alpha_composite(dst_im, src_im, x, y):
    """Safely alpha-composites `src_im` onto `dst_im` at (x, y) even if x/y are negative or overflow bounds."""
    dw, dh = dst_im.size
    sw, sh = src_im.size
    src_x0 = max(0, -x)
    src_y0 = max(0, -y)
    dst_x0 = max(0, x)
    dst_y0 = max(0, y)
    copy_w = min(sw - src_x0, dw - dst_x0)
    copy_h = min(sh - src_y0, dh - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return
    if src_x0 == 0 and src_y0 == 0 and copy_w == sw and copy_h == sh:
        dst_im.alpha_composite(src_im, (dst_x0, dst_y0))
    else:
        patch = src_im.crop((src_x0, src_y0, src_x0 + copy_w, src_y0 + copy_h))
        dst_im.alpha_composite(patch, (dst_x0, dst_y0))


def _fit_caption_font(draw, text, max_w, base_px, family="segoe"):
    """Loads a studio font sized down if needed so `text` fits cleanly within `max_w` pixels."""
    px = max(int(base_px), 12)
    font = _load_studio_font(px, bold=False, family=family)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    while tw > max_w and px > 12:
        px = max(12, int(px * (max_w / float(max(tw, 1))) * 0.95))
        font = _load_studio_font(px, bold=False, family=family)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        if px == 12:
            break
    return font, bbox


_HEIF_REGISTERED = False


def _open_image_rgba_exif(image_path):
    """Opens an image via Pillow (including iPhone .HEIC/.HEIF) with EXIF orientation auto-corrected."""
    global _HEIF_REGISTERED
    ext = os.path.splitext(str(image_path))[1].lower()
    if ext in (".heic", ".heif") and not _HEIF_REGISTERED:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _HEIF_REGISTERED = True
        except Exception:
            pass
    try:
        with Image.open(image_path) as im:
            im = ImageOps.exif_transpose(im)
            return im.convert("RGBA")
    except Exception:
        if ext in (".heic", ".heif"):
            import subprocess
            from studio_platform import resolve_ffmpeg_exe
            raw = subprocess.check_output(
                [resolve_ffmpeg_exe(), "-v", "error", "-i", str(image_path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
            )
            import io
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGBA")
        raise


def render_photo_clip_base_frame(image_path, target_w, target_h, fit_mode="smart_crop", focus_xy=None):
    """Renders an EXIF-corrected still photo into a (target_h, target_w, 3) uint8 BGR frame
    using 'smart_crop' (cover), 'blur_pad' (cinema blurred backdrop), or 'contain' (dark matte)."""
    rgba = _open_image_rgba_exif(image_path)
    rgb = np.array(rgba.convert("RGB"))
    src_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sh, sw = src_bgr.shape[:2]
    mode = str(fit_mode or "smart_crop").strip().lower()

    if mode == "smart_crop":
        scale = max(target_w / float(max(sw, 1)), target_h / float(max(sh, 1)))
        rw = max(target_w, int(round(sw * scale)))
        rh = max(target_h, int(round(sh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
        resized = cv2.resize(src_bgr, (rw, rh), interpolation=interp)
        if focus_xy and isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2:
            fx, fy = float(focus_xy[0]), float(focus_xy[1])
        else:
            fx, fy = detect_face_center_norm(src_bgr, fallback_xy=(0.5, 0.45))
        cx = int(round(np.clip(fx, 0.0, 1.0) * rw))
        cy = int(round(np.clip(fy, 0.0, 1.0) * rh))
        x0 = max(0, min(rw - target_w, cx - target_w // 2))
        y0 = max(0, min(rh - target_h, cy - target_h // 2))
        return np.ascontiguousarray(resized[y0:y0 + target_h, x0:x0 + target_w])

    # 'blur_pad' or 'contain'
    scale = min(target_w / float(max(sw, 1)), target_h / float(max(sh, 1)))
    fw = max(2, min(target_w, int(round(sw * scale))))
    fh = max(2, min(target_h, int(round(sh * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    fg = cv2.resize(src_bgr, (fw, fh), interpolation=interp)

    if mode == "blur_pad":
        bg_scale = max(target_w / float(max(sw, 1)), target_h / float(max(sh, 1)))
        bw = max(target_w, int(round(sw * bg_scale)))
        bh = max(target_h, int(round(sh * bg_scale)))
        bg = cv2.resize(src_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        bx0 = (bw - target_w) // 2
        by0 = (bh - target_h) // 2
        bg = bg[by0:by0 + target_h, bx0:bx0 + target_w]
        bg_small = cv2.resize(bg, (max(target_w // 8, 32), max(target_h // 8, 32)), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=9.0)
        canvas = cv2.resize(bg_small, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.convertScaleAbs(canvas, alpha=0.58, beta=0)
    else:
        canvas = np.full((target_h, target_w, 3), 14, dtype=np.uint8)

    ox = (target_w - fw) // 2
    oy = (target_h - fh) // 2
    canvas[oy:oy + fh, ox:ox + fw] = fg
    return canvas


def build_image_overlay_plate(
    w,
    h,
    image_path,
    y_pct=10.0,
    width_pct=82.0,
    corner_radius=20,
    x_pct=50.0,
    max_height_pct=None,
    fit_mode="contain",
    aspect_ratio=None,
    frame_style="card",
    border_px=0,
    border_color="#FFFFFF",
    tilt_deg=0.0,
    caption=None,
    caption_font=None,
    caption_color=None,
    shadow=True,
):
    """Renders and caches a floating picture overlay plate (bgr, alpha_f32) with EXIF auto-orientation,
    smart aspect/height bounding, optional frame styles ('card', 'clean', 'border', 'polaroid', 'glass'),
    optional tilt rotation, optional caption, and soft drop shadow."""
    if not image_path or not os.path.exists(image_path):
        return None

    xp = float(np.clip(float(x_pct if x_pct is not None else 50.0), 4.0, 96.0))
    yp = float(np.clip(float(y_pct if y_pct is not None else 10.0), 4.0, 96.0))
    wp = float(np.clip(float(width_pct if width_pct is not None else 82.0), 10.0, 100.0))
    mhp = float(np.clip(float(max_height_pct), 10.0, 100.0)) if max_height_pct is not None else None
    cr = int(max(0, corner_radius))
    fmode = str(fit_mode or "contain").strip().lower()
    ar_val = _parse_aspect_ratio_val(aspect_ratio)
    fstyle = str(frame_style or "card").strip().lower()
    bpx = int(max(0, border_px or 0))
    bcol = str(border_color or "#FFFFFF").strip()
    tilt = float(np.clip(float(tilt_deg or 0.0), -35.0, 35.0))
    cap_txt = _sanitize_font_text(caption) if caption else ""
    use_shadow = bool(shadow)
    mtime = int(os.path.getmtime(image_path))

    cache_key = (
        "img_ov_v2", w, h, os.path.abspath(image_path), mtime,
        round(xp, 2), round(yp, 2), round(wp, 2),
        round(mhp, 2) if mhp is not None else None,
        cr, fmode, round(ar_val, 4) if ar_val else None,
        fstyle, bpx, bcol, round(tilt, 2), cap_txt, caption_font, caption_color, use_shadow,
    )
    cached_img = _plate_cache_get(cache_key)
    if cached_img is not None:
        return cached_img

    src_im = _open_image_rgba_exif(image_path)
    src_w, src_h = max(src_im.width, 1), max(src_im.height, 1)

    # Target box dimensions
    box_w = max(int(round(w * (wp / 100.0))), 64)
    max_h_px = max(int(round(h * (mhp / 100.0))), 48) if mhp is not None else None

    if ar_val is not None:
        # Center-crop source to requested aspect ratio
        cur_ar = src_w / float(src_h)
        if cur_ar > ar_val:
            new_w = max(1, int(round(src_h * ar_val)))
            left = (src_w - new_w) // 2
            src_im = src_im.crop((left, 0, left + new_w, src_h))
        elif cur_ar < ar_val:
            new_h = max(1, int(round(src_w / ar_val)))
            top = (src_h - new_h) // 2
            src_im = src_im.crop((0, top, src_w, top + new_h))
        src_w, src_h = max(src_im.width, 1), max(src_im.height, 1)

    if fmode == "cover" and max_h_px is not None:
        card_w = box_w
        card_h = max_h_px
        scale = max(card_w / float(src_w), card_h / float(src_h))
        rw = max(card_w, int(round(src_w * scale)))
        rh = max(card_h, int(round(src_h * scale)))
        tmp = src_im.resize((rw, rh), Image.Resampling.LANCZOS)
        left = (rw - card_w) // 2
        top = (rh - card_h) // 2
        card_im = tmp.crop((left, top, left + card_w, top + card_h))
    else:
        card_w = box_w
        card_h = max(int(round(src_h * (card_w / float(src_w)))), 32)
        if max_h_px is not None and card_h > max_h_px:
            card_h = max_h_px
            card_w = max(int(round(src_w * (card_h / float(src_h)))), 48)
        card_im = src_im.resize((card_w, card_h), Image.Resampling.LANCZOS)

    # Rounded corner mask (when cr == 0, preserve source PNG RGBA transparency for shaped banners/stickers)
    if cr > 0:
        mask = Image.new("L", (card_w, card_h), 0)
        mdraw = ImageDraw.Draw(mask)
        mdraw.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=min(cr, card_w // 2, card_h // 2), fill=255)
        existing_a = card_im.split()[3]
        # Combine with existing alpha so transparent PNGs with rounded corners stay clean
        comb_a = Image.fromarray(
            np.minimum(np.array(existing_a, dtype=np.uint8), np.array(mask, dtype=np.uint8))
        )
        card_im.putalpha(comb_a)

    # Apply framing styles (polaroid, border, glass) and optional caption
    scale_ref = min(w, h) / 1080.0
    if fstyle == "polaroid":
        pad_side = max(int(round(20 * scale_ref)), 10)
        pad_top = max(int(round(20 * scale_ref)), 10)
        pad_bot = max(int(round((78 if cap_txt else 56) * scale_ref)), 28)
        pw = card_w + pad_side * 2
        ph = card_h + pad_top + pad_bot
        frame_im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        fdraw = ImageDraw.Draw(frame_im)
        paper_rgba = _parse_hex_rgba(bcol if bcol != "#FFFFFF" else "#FAF8F4", fallback=(250, 248, 244, 255))
        outer_cr = max(cr, 6)
        fdraw.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=outer_cr, fill=paper_rgba)
        frame_im.alpha_composite(card_im, (pad_side, pad_top))
        if cap_txt:
            cap_px = max(int(round(28 * scale_ref)), 14)
            cfont, bbox = _fit_caption_font(fdraw, cap_txt, max(pw - pad_side * 2, 40), cap_px, family=caption_font or "georgia")
            c_rgba = _parse_hex_rgba(caption_color or "#242424", fallback=(36, 36, 36, 255))
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (pw - tw) // 2
            ty = pad_top + card_h + max((pad_bot - th) // 2 - 2, 4)
            fdraw.text((tx, ty), cap_txt, font=cfont, fill=c_rgba)
        card_im = frame_im
        card_w, card_h = pw, ph
        cr = outer_cr
    elif fstyle == "glass":
        pad = max(int(round(14 * scale_ref)), 8)
        cap_extra = max(int(round(44 * scale_ref)), 24) if cap_txt else 0
        pw = card_w + pad * 2
        ph = card_h + pad * 2 + cap_extra
        frame_im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        fdraw = ImageDraw.Draw(frame_im)
        outer_cr = max(cr + pad // 2, 16)
        fdraw.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=outer_cr, fill=(18, 20, 24, 175), outline=(255, 255, 255, 70), width=2)
        frame_im.alpha_composite(card_im, (pad, pad))
        if cap_txt:
            cap_px = max(int(round(26 * scale_ref)), 14)
            cfont, bbox = _fit_caption_font(fdraw, cap_txt, max(pw - pad * 2 - 8, 40), cap_px, family=caption_font or "segoe")
            c_rgba = _parse_hex_rgba(caption_color or "#FAF9F6", fallback=(250, 249, 246, 255))
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (pw - tw) // 2
            ty = pad + card_h + max((cap_extra + pad - th) // 2 - 2, 4)
            fdraw.text((tx, ty), cap_txt, font=cfont, fill=c_rgba)
        card_im = frame_im
        card_w, card_h = pw, ph
        cr = outer_cr
    else:
        if fstyle == "border" and bpx == 0:
            bpx = max(int(round(5 * scale_ref)), 3)
        if bpx > 0:
            pw = card_w + bpx * 2
            ph = card_h + bpx * 2
            frame_im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            fdraw = ImageDraw.Draw(frame_im)
            b_rgba = _parse_hex_rgba(bcol, fallback=(255, 255, 255, 255))
            outer_cr = (cr + bpx) if cr > 0 else 0
            if outer_cr > 0:
                fdraw.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=outer_cr, fill=b_rgba)
            else:
                fdraw.rectangle([0, 0, pw - 1, ph - 1], fill=b_rgba)
            frame_im.alpha_composite(card_im, (bpx, bpx))
            card_im = frame_im
            card_w, card_h = pw, ph
            cr = outer_cr
        if cap_txt:
            # Clean translucent dark caption pill anchored at bottom of card
            cap_px = max(int(round(24 * scale_ref)), 14)
            tmp_draw = ImageDraw.Draw(card_im)
            px_pad = max(int(round(18 * scale_ref)), 10)
            py_pad = max(int(round(8 * scale_ref)), 5)
            cfont, bbox = _fit_caption_font(tmp_draw, cap_txt, max(card_w - px_pad * 2 - 24, 40), cap_px, family=caption_font or "segoe")
            c_rgba = _parse_hex_rgba(caption_color or "#FFFFFF", fallback=(255, 255, 255, 255))
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pill_w = min(card_w - 16, tw + px_pad * 2)
            pill_h = th + py_pad * 2
            px0 = (card_w - pill_w) // 2
            py0 = max(8, card_h - pill_h - max(int(round(14 * scale_ref)), 8))
            pill_ov = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            pdraw = ImageDraw.Draw(pill_ov)
            pdraw.rounded_rectangle([px0, py0, px0 + pill_w, py0 + pill_h], radius=pill_h // 2, fill=(14, 14, 16, 185))
            pdraw.text((px0 + (pill_w - tw) // 2, py0 + py_pad - 2), cap_txt, font=cfont, fill=c_rgba)
            card_im = Image.alpha_composite(card_im, pill_ov)

    # Optional subtle editorial tilt rotation
    if abs(tilt) > 0.1:
        card_im = card_im.rotate(-tilt, resample=Image.Resampling.BICUBIC, expand=True)
        card_w, card_h = card_im.size

    # Full-frame RGBA canvas with optional soft drop shadow
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    margin_x = 0 if wp >= 99.5 else 16
    margin_y = 0 if (mhp is not None and mhp >= 99.5) else 16
    x0 = int(round(w * (xp / 100.0))) - card_w // 2
    y0 = int(round(h * (yp / 100.0))) - card_h // 2
    if card_w <= w - 2 * margin_x:
        x0 = max(margin_x, min(w - card_w - margin_x, x0))
    if card_h <= h - 2 * margin_y:
        y0 = max(margin_y, min(h - card_h - margin_y, y0))

    if use_shadow and fstyle != "clean":
        shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        if cr > 0 and abs(tilt) <= 0.1 and fstyle == "card" and x0 >= 0 and y0 >= 0:
            sdraw = ImageDraw.Draw(shadow_layer)
            sdraw.rounded_rectangle([x0, y0 + 10, x0 + card_w - 1, y0 + card_h + 9], radius=cr, fill=(0, 0, 0, 155))
        else:
            src_a = card_im.split()[3].point(lambda p: int(p * 0.55))
            sh_patch = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            sh_patch.paste((0, 0, 0, 255), (0, 0), src_a)
            _safe_alpha_composite(shadow_layer, sh_patch, x0, y0 + 9)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))
        canvas = Image.alpha_composite(canvas, shadow_layer)

    _safe_alpha_composite(canvas, card_im, x0, y0)

    arr = np.array(canvas)
    bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (arr[:, :, 3].astype(np.float32) / 255.0)
    plate = (bgr, alpha)
    _plate_cache_put(cache_key, plate)
    return plate


def composite_pictures_on_frame(frame_bgr, t_sec, picture_items):
    """Composites active first-class `pictures[]` overlays at timeline timestamp `t_sec`.
    Supports layout presets (`top_card`, `center_showcase`, `pip_top_right`, `polaroid`, `split_top`,
    `fullscreen`, etc.), smooth animations (`pop_in`, `fade`, `slide_down`, `slide_up`, `slide_left`,
    `slide_right`, `zoom_in`), optional `ken_burns` motion, and optional `dim_background`."""
    if not picture_items:
        return frame_bgr

    active_items = []
    for item in picture_items:
        if not isinstance(item, dict):
            continue
        p_path = item.get("path") or item.get("image_path")
        if not p_path:
            continue
        s0 = float(item.get("start_sec", 0.0) or 0.0)
        s1 = float(item.get("end_sec", 0.0) or 0.0)
        if s0 <= t_sec <= s1 and s1 > s0:
            active_items.append(item)
    if not active_items:
        return frame_bgr

    out_frame = frame_bgr
    h, w = out_frame.shape[:2]

    for raw_item in active_items:
        layout_name = str(raw_item.get("layout") or raw_item.get("preset") or "").strip().lower()
        cfg = dict(PICTURE_LAYOUT_PRESETS.get(layout_name, {}))
        cfg.update(raw_item)

        img_path = cfg.get("path") or cfg.get("image_path")
        s0 = float(cfg.get("start_sec", 0.0))
        s1 = float(cfg.get("end_sec", 0.0))
        dur = max(s1 - s0, 0.15)
        elapsed = max(0.0, t_sec - s0)
        rem = max(0.0, s1 - t_sec)

        xp = float(cfg.get("x_pct", 50.0))
        yp = float(cfg.get("y_pct", 24.0))
        plate = build_image_overlay_plate(
            w,
            h,
            img_path,
            y_pct=yp,
            width_pct=cfg.get("width_pct", 78.0),
            corner_radius=int(cfg.get("corner_radius", 20)),
            x_pct=xp,
            max_height_pct=cfg.get("max_height_pct", None),
            fit_mode=cfg.get("fit_mode", "contain"),
            aspect_ratio=cfg.get("aspect_ratio", None),
            frame_style=cfg.get("frame_style", "card"),
            border_px=int(cfg.get("border_px", 0) or 0),
            border_color=cfg.get("border_color", "#FFFFFF"),
            tilt_deg=float(cfg.get("tilt_deg", 0.0) or 0.0),
            caption=cfg.get("caption", None),
            caption_font=cfg.get("caption_font", None),
            caption_color=cfg.get("caption_color", None),
            shadow=bool(cfg.get("shadow", True)),
        )
        if plate is None:
            continue

        s_bgr, s_alpha = plate
        anim = str(cfg.get("animation", "pop_in") or "pop_in").strip().lower()
        fi_dur = float(cfg.get("fade_in_sec", min(0.28, dur * 0.25)) or min(0.28, dur * 0.25))
        fo_dur = float(cfg.get("fade_out_sec", min(0.24, dur * 0.25)) or min(0.24, dur * 0.25))
        fi_dur = max(min(fi_dur, dur * 0.48), 0.04)
        fo_dur = max(min(fo_dur, dur * 0.48), 0.04)

        fade_in = float(smootherstep(min(elapsed / fi_dur, 1.0)))
        fade_out = float(smootherstep(min(rem / fo_dur, 1.0)))
        opacity = float(np.clip(float(cfg.get("opacity", 1.0) or 1.0), 0.0, 1.0))
        vis = fade_in * fade_out * opacity
        if vis <= 0.008:
            continue

        # Optional smooth background dimming behind the shared picture
        dim_bg = float(np.clip(float(cfg.get("dim_background", 0.0) or 0.0), 0.0, 0.85))
        if dim_bg > 0.01:
            bg_gain = 1.0 - dim_bg * vis
            out_frame = cv2.convertScaleAbs(out_frame, alpha=float(bg_gain), beta=0)

        # Compute transform (translation + scale) around the card's anchor center (cx, cy)
        cx = w * (float(np.clip(xp, 4.0, 96.0)) / 100.0)
        cy = h * (float(np.clip(yp, 4.0, 96.0)) / 100.0)
        dx, dy, scale = 0.0, 0.0, 1.0

        if anim == "pop_in":
            in_u = min(elapsed / max(fi_dur, 0.06), 1.0)
            out_u = min(rem / max(fo_dur, 0.06), 1.0)
            # Gentle overshoot spring curve: 0.86 -> 1.018 -> 1.0
            if in_u < 1.0:
                sp = smootherstep(in_u)
                overshoot = float(np.sin(in_u * np.pi)) * 0.022
                scale *= (0.86 + 0.14 * sp + overshoot)
            if out_u < 1.0:
                scale *= (0.92 + 0.08 * smootherstep(out_u))
        elif anim == "zoom_in":
            in_u = min(elapsed / max(fi_dur, 0.06), 1.0)
            scale *= (0.90 + 0.10 * smootherstep(in_u))
        elif anim in ("drop_from_top", "slide_down"):
            slide_dur = min(0.45, dur * 0.35)
            sp = float(smootherstep(min(elapsed / max(slide_dur, 0.05), 1.0)))
            dy = -(1.0 - sp) * h * 0.22
        elif anim == "slide_up":
            slide_dur = min(0.45, dur * 0.35)
            sp = float(smootherstep(min(elapsed / max(slide_dur, 0.05), 1.0)))
            dy = (1.0 - sp) * h * 0.22
        elif anim == "slide_left":
            slide_dur = min(0.42, dur * 0.35)
            sp = float(smootherstep(min(elapsed / max(slide_dur, 0.05), 1.0)))
            dx = (1.0 - sp) * w * 0.35
        elif anim == "slide_right":
            slide_dur = min(0.42, dur * 0.35)
            sp = float(smootherstep(min(elapsed / max(slide_dur, 0.05), 1.0)))
            dx = -(1.0 - sp) * w * 0.35

        # Optional subtle Ken Burns slow push-in/pull-out while displayed
        kb = cfg.get("ken_burns", None)
        if kb:
            life_p = float(smootherstep(elapsed / dur))
            if isinstance(kb, str):
                kbs = kb.strip().lower()
                if kbs in ("in", "push_in", "zoom_in"):
                    scale *= (1.0 + 0.055 * life_p)
                elif kbs in ("out", "pull_out", "zoom_out"):
                    scale *= (1.055 - 0.055 * life_p)
            elif isinstance(kb, (int, float)) and abs(float(kb)) > 1e-4:
                amt_kb = float(np.clip(float(kb), -0.20, 0.20))
                scale *= (1.0 + amt_kb * life_p) if amt_kb > 0 else (1.0 - amt_kb * (1.0 - life_p))

        if abs(dx) > 0.25 or abs(dy) > 0.25 or abs(scale - 1.0) > 0.0015:
            tx = cx * (1.0 - scale) + dx
            ty = cy * (1.0 - scale) + dy
            M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
            w_bgr = cv2.warpAffine(s_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            w_a = cv2.warpAffine(s_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * np.float32(vis)
            out_frame = fast_blend_bgr(w_bgr, out_frame, w_a)
        else:
            out_frame = fast_blend_bgr(s_bgr, out_frame, s_alpha * np.float32(vis))

    return out_frame


def _apply_bright_bg_subtitle_contrast(frame_bgr, s_alpha, vis, luma_threshold=150.0):
    """For box-less light subtitle styles (e.g. clean_minimal), detects bright local backgrounds
    (snow, sky, white walls) under the text ROI and adds a subtle feathered dark halo behind the
    glyphs so white text stays crisp without altering dark/normal scenes."""
    rows = np.any(s_alpha > 0.15, axis=1)
    if not np.any(rows):
        return frame_bgr
    cols = np.any(s_alpha > 0.15, axis=0)
    y_idx = np.flatnonzero(rows)
    x_idx = np.flatnonzero(cols)
    y0, y1 = int(y_idx[0]), int(y_idx[-1]) + 1
    x0, x1 = int(x_idx[0]), int(x_idx[-1]) + 1

    roi = frame_bgr[y0:y1, x0:x1]
    bg_luma = float(
        0.114 * np.mean(roi[:, :, 0]) + 0.587 * np.mean(roi[:, :, 1]) + 0.299 * np.mean(roi[:, :, 2])
    )
    if bg_luma <= float(luma_threshold):
        return frame_bgr

    boost = min(1.0, (bg_luma - float(luma_threshold)) / 55.0)
    h, w = frame_bgr.shape[:2]
    pad = max(8, int(round(min(h, w) * 0.016)))
    ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
    rx0, rx1 = max(0, x0 - pad), min(w, x1 + pad)

    a_roi = np.clip(s_alpha[ry0:ry1, rx0:rx1], 0.0, 1.0).astype(np.float32)
    k = max(3, (pad // 2) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(a_roi, kern, iterations=1)
    bk = max(5, (pad | 1))
    halo = cv2.GaussianBlur(dilated, (bk, bk), sigmaX=max(2.5, pad * 0.42))
    h_max = float(halo.max())
    if h_max > 1e-4:
        halo = halo / h_max

    out = frame_bgr.copy()
    sub = out[ry0:ry1, rx0:rx1].astype(np.float32)
    atten = 1.0 - halo[:, :, None] * np.float32(0.62 * boost * float(vis))
    out[ry0:ry1, rx0:rx1] = np.clip(sub * atten, 0.0, 255.0).astype(np.uint8)
    return out


def composite_subtitle_on_frame(
    frame_bgr,
    t_sec,
    subtitle_cues,
    default_style="clean_minimal",
    default_position="bottom",
    default_y_pct=None,
    default_font=None,
    default_color=None,
    default_size=None,
    default_max_lines=None,
):
    """Composites any active Romanian subtitle cue at master timeline timestamp `t_sec` onto `frame_bgr`."""
    if not subtitle_cues:
        return frame_bgr

    active_cues = [cue for cue in subtitle_cues if cue["start_sec"] <= t_sec <= cue["end_sec"]]
    if not active_cues:
        return frame_bgr

    out_frame = frame_bgr
    h, w = out_frame.shape[:2]
    for active_cue in active_cues:
        img_path = active_cue.get("image_path")
        text = active_cue.get("text", "")
        if not text and not img_path:
            continue

        dur = max(active_cue["end_sec"] - active_cue["start_sec"], 0.15)
        anim = str(active_cue.get("animation") or "").lower().strip()

        if img_path:
            plate = build_image_overlay_plate(
                w,
                h,
                img_path,
                y_pct=active_cue.get("y_pct", 10.0),
                width_pct=active_cue.get("width_pct", 82.0),
                corner_radius=int(active_cue.get("corner_radius", 20)),
            )
            if plate is None:
                continue
        else:
            style = str(active_cue.get("style") or default_style or "clean_minimal").lower().strip()
            position = str(active_cue.get("position") or default_position or "bottom").lower().strip()
            y_pct = active_cue.get("y_pct", default_y_pct)
            font_name = active_cue.get("font", default_font)
            if active_cue.get("bold") and font_name:
                fk = str(font_name).lower().strip()
                if f"{fk}_bold" in SUBTITLE_FONTS:
                    font_name = f"{fk}_bold"
            text_color = active_cue.get("color", default_color)
            font_size_base = active_cue.get("size", default_size)
            highlight_words = active_cue.get("highlight_words", None)
            max_lines_override = active_cue.get("max_lines", default_max_lines)

            # Determine active word index if style is reel_karaoke or tiktok_pop
            active_word_idx = None
            words_list = text.split()
            if style in ("reel_karaoke", "tiktok_pop") and len(words_list) > 1:
                cue_words = active_cue.get("words")
                if isinstance(cue_words, list) and len(cue_words) == len(words_list):
                    for wi, w_info in enumerate(cue_words):
                        if float(w_info.get("start_sec", 0.0)) <= t_sec <= float(w_info.get("end_sec", 999.0)) + 0.08:
                            active_word_idx = wi
                            break
                if active_word_idx is None:
                    rel_p = np.clip((t_sec - active_cue["start_sec"]) / max(dur, 0.1), 0.0, 0.999)
                    active_word_idx = int(rel_p * len(words_list))

            reveal_chars = None
            show_cursor = False
            if anim == "typewriter_drop":
                elapsed = max(0.0, t_sec - active_cue["start_sec"])
                type_dur = float(active_cue.get("type_duration_sec", min(dur * 0.72, 1.9)))
                total_ch = max(len(text), 1)
                reveal_chars = max(1, min(total_ch, int(round((elapsed / max(type_dur, 0.12)) * total_ch))))
                show_cursor = (elapsed < type_dur + 0.30) and (elapsed < type_dur or (int(elapsed * 6.0) % 2 == 0))

            plate = build_subtitle_plate(
                w,
                h,
                text,
                style=style,
                position=position,
                active_word_idx=active_word_idx,
                highlight_words=highlight_words,
                y_pct=y_pct,
                font_name=font_name,
                text_color=text_color,
                font_size_base=font_size_base,
                max_lines_override=max_lines_override,
                reveal_chars=reveal_chars,
                show_cursor=show_cursor,
            )
            if plate is None:
                continue

        s_bgr, s_alpha = plate
        if anim in ("drop_from_top", "typewriter_drop"):
            elapsed = t_sec - active_cue["start_sec"]
            rem = active_cue["end_sec"] - t_sec
            is_tw = (anim == "typewriter_drop")
            slide_dur = min(0.50 if is_tw else 0.55, dur * 0.40)
            fade_in = smootherstep(min(elapsed / (0.16 if is_tw else min(0.32, dur * 0.35)), 1.0))
            fade_out = smootherstep(min(rem / min(0.26, dur * 0.30), 1.0))
            vis = float(fade_in * fade_out)
            if vis <= 0.01:
                continue
            slide_p = smootherstep(min(elapsed / max(slide_dur, 0.05), 1.0))
            dy = -int(round((1.0 - slide_p) * h * (0.14 if is_tw else 0.24)))
            if dy != 0:
                M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy)]], dtype=np.float32)
                w_bgr = cv2.warpAffine(s_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                w_a = cv2.warpAffine(s_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * np.float32(vis)
                out_frame = fast_blend_bgr(w_bgr, out_frame, w_a)
            else:
                out_frame = fast_blend_bgr(s_bgr, out_frame, s_alpha * np.float32(vis))
            continue

        fade_in = smootherstep(min((t_sec - active_cue["start_sec"]) / min(0.10, dur * 0.25), 1.0))
        fade_out = smootherstep(min((active_cue["end_sec"] - t_sec) / min(0.10, dur * 0.25), 1.0))
        vis = float(fade_in * fade_out)
        if vis <= 0.01:
            continue

        if not img_path and style in ("clean_minimal", "editorial_warm", "minimal_outline"):
            out_frame = _apply_bright_bg_subtitle_contrast(out_frame, s_alpha, vis)
        out_frame = fast_blend_bgr(s_bgr, out_frame, s_alpha * np.float32(vis))

    return out_frame


def apply_video_frame_motion(frame_bgr, frame_idx, total_frames, effect="none"):
    """Applies subtle cinematic camera motion ('slow_zoom_in', 'punch_in', 'slow_zoom_out') to video clip frames."""
    if not effect or effect in ("none", "static", "parallax_push"):
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    p = smootherstep(frame_idx / float(max(total_frames - 1, 1)))
    if effect in ("slow_zoom_in", "ken_burns_in"):
        z = 1.0 + 0.08 * p
    elif effect in ("slow_zoom_out", "ken_burns_out"):
        z = 1.08 - 0.08 * p
    elif effect == "punch_in":
        z = 1.12
    else:
        return frame_bgr
    M = np.array([[z, 0, (w / 2.0) * (1 - z)], [0, z, (h / 2.0) * (1 - z)]], dtype=np.float32)
    return cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def render_transition_frames(frames_tail_a, frames_head_b, trans_type="crossfade"):
    """Generates `n` cinema-grade transition frames blending the tail of Clip A into the head of Clip B.

    Supported pro transitions (besides Hard Cut = `none`, handled with 0 overlap):
      1. `dip_to_black`   — Smooth S-curve fade through pure black (chapter breaks / hero shots)
      2. `crossfade`      — Smooth S-curve film dissolve (slow-mo / emotional continuity)
      3. `luma_fade`      — Soft organic luminance-weighted dissolve (highlights lead, shadows follow)
      4. `focus_rack`     — Optical prime-lens defocus-to-refocus pull with subtle breathing scale
      5. `whip_pan_right` / `whip_pan_left` — Motivated directional motion-blur pan for dynamic B-roll
    """
    n = min(len(frames_tail_a), len(frames_head_b))
    if n == 0:
        return []
    t = str(trans_type or "crossfade").strip().lower()
    if t in ("none", "cut", "hard_cut", ""):
        half = n // 2
        return list(frames_tail_a[:half]) + list(frames_head_b[half:n])

    h, w = frames_tail_a[0].shape[:2]
    out = []

    for i in range(n):
        p = (i + 1) / float(n + 1)
        s = smootherstep(p)
        fA = frames_tail_a[i]
        fB = frames_head_b[i]

        if t in ("zoom_in", "smooth_zoom_in"):
            # Silky cinema optical zoom-in: scales Clip A smoothly up (+14%) centered on upper subject
            # so it lands cleanly on Clip B's tighter focal length with zero double-head ghosting.
            cx, cy = w * 0.48, h * 0.42
            zA = 1.0 + 0.14 * s
            MA = np.array([[zA, 0.0, cx * (1.0 - zA)], [0.0, zA, cy * (1.0 - zA)]], dtype=np.float32)
            wA = cv2.warpAffine(fA, MA, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            zB = 1.0 + 0.025 * (1.0 - s)
            MB = np.array([[zB, 0.0, cx * (1.0 - zB)], [0.0, zB, cy * (1.0 - zB)]], dtype=np.float32)
            wB = cv2.warpAffine(fB, MB, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            b_mix = smootherstep(float(np.clip((p - 0.22) / 0.66, 0.0, 1.0)))
            blended = cv2.addWeighted(wA, 1.0 - b_mix, wB, b_mix, 0)
            env = float(np.sin(p * np.pi))
            if env > 0.12:
                blended = radial_blur(blended, strength=0.042 * env, steps=5)
            out.append(blended)

        elif t == "dip_to_black":
            # Crisp 1-frame cinema dip through black (symmetric S-curve, zero sluggish pause)
            if p < 0.5 - (0.5 / float(n + 1)):
                gain = 1.0 - smootherstep(p / 0.5)
                out.append(cv2.convertScaleAbs(fA, alpha=float(gain), beta=0))
            elif p <= 0.5 + (0.5 / float(n + 1)):
                out.append(np.zeros_like(fA))
            else:
                gain = smootherstep((p - 0.5) / 0.5)
                out.append(cv2.convertScaleAbs(fB, alpha=float(gain), beta=0))

        elif t == "luma_fade":
            grayB = cv2.cvtColor(fB, cv2.COLOR_BGR2GRAY)
            grayB = cv2.GaussianBlur(grayB, (31, 31), 0).astype(np.float32) / 255.0
            mask = np.clip((grayB - (1.0 - s * 1.4)) / 0.4, 0.0, 1.0).astype(np.float32)
            out.append(fast_blend_bgr(fB, fA, mask))

        elif t in ("focus_rack", "iris_blur_in"):
            # Cinema lens rack-focus pull: smooth optical defocus + subtle 3.5% lens breathing
            env = float(np.sin(p * np.pi))
            z = 1.0 + 0.035 * env
            blend = cv2.addWeighted(fA, 1.0 - s, fB, s, 0)
            M = np.array([[z, 0, (w / 2.0) * (1.0 - z)], [0, z, (h / 2.0) * (1.0 - z)]], dtype=np.float32)
            warped = cv2.warpAffine(blend, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            ksize = int(env * 23) * 2 + 1
            if ksize >= 3:
                warped = cv2.GaussianBlur(warped, (ksize, ksize), 0)
            out.append(warped)

        elif t.startswith("whip_pan"):
            # Motivated directional whip pan with cosine-weighted motion blur and subtle scale momentum
            env = float(np.sin(p * np.pi))
            z = 1.0 + 0.04 * env
            M = np.array([[z, 0, (w / 2.0) * (1.0 - z)], [0, z, (h / 2.0) * (1.0 - z)]], dtype=np.float32)
            zA = cv2.warpAffine(fA, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            zB = cv2.warpAffine(fB, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            canvas = np.zeros_like(fA)
            if "left" in t:
                shA = int(round(w * s))
                shB = shA - w
                if shA < w:
                    canvas[:, shA:] = zA[:, :w - shA]
                if shB + w > 0:
                    canvas[:, :shB + w] = zB[:, -shB:]
            else:  # right
                shA = -int(round(w * s))
                shB = w + shA
                if shA + w > 0:
                    canvas[:, :shA + w] = zA[:, -shA:]
                if shB < w:
                    canvas[:, shB:] = zB[:, :w - shB]
            b_len = int(env * 49) + 1
            if b_len > 2:
                kx = np.hanning(b_len + 2)[1:-1].astype(np.float32)
                kx /= max(float(kx.sum()), 1e-6)
                canvas = cv2.filter2D(canvas, -1, kx.reshape(1, -1))
            out.append(canvas)

        elif t in ("bw_fade", "bw_dissolve", "color_to_bw"):
            # Cinema B&W color fade transition: Clip A smoothly drains to monochrome, dissolves cleanly
            # in cohesive B&W at midpoint, and Clip B blooms smoothly back into full color.
            bw_amt = float(np.clip(np.sin(p * np.pi) ** 0.75, 0.0, 1.0))
            blended = cv2.addWeighted(fA, 1.0 - s, fB, s, 0)
            out.append(apply_bw_blend(blended, bw_amt, bw_style="cinema"))

        else:  # crossfade (default smooth S-curve dissolve)
            out.append(cv2.addWeighted(fA, 1.0 - s, fB, s, 0))

    return out
