"""
Cross-Platform OS & Environment Configuration for Local AI Video Studio.

Performs a single startup OS check (IS_WINDOWS / IS_MACOS) so all studio modules
adapt paths, hardware encoders, FFmpeg binaries, and fonts cleanly while
preserving 100% of existing Windows behavior.
"""

import json
import os
import platform
import shutil
import sys

# ==============================================================================
# 1. STARTUP OS DETECTION FLAG
# ==============================================================================
_RAW_SYSTEM = platform.system().lower()
IS_WINDOWS = (_RAW_SYSTEM == "windows") or sys.platform.startswith("win")
IS_MACOS = (_RAW_SYSTEM == "darwin") or (sys.platform == "darwin")
PLATFORM_NAME = "windows" if IS_WINDOWS else ("macos" if IS_MACOS else _RAW_SYSTEM)
MACHINE_ARCH = platform.machine().lower()

# ==============================================================================
# 2. REPO & OPTIONAL PER-MACHINE CONFIG (studio_config.json)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
STUDIO_CONFIG_PATH = os.path.join(REPO_ROOT, "studio_config.json")


def _load_studio_config():
    if os.path.isfile(STUDIO_CONFIG_PATH):
        try:
            with open(STUDIO_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


_CFG = _load_studio_config()


def _expand_path(p):
    return os.path.normpath(os.path.expanduser(str(p)))


# ==============================================================================
# 3. OS-AWARE DEFAULT PATHS (100% unchanged on Windows)
# ==============================================================================
if IS_WINDOWS:
    _default_media_root = r"D:\SonyCamera"
    PREFERRED_HW_ENCODER = "h264_amf"
    HW_ENCODER_LABEL = "AMD VCN 4.0 Hardware Media Engine"
elif IS_MACOS:
    _default_media_root = os.path.expanduser("~/SonyCamera")
    PREFERRED_HW_ENCODER = "h264_videotoolbox"
    HW_ENCODER_LABEL = "Apple VideoToolbox Hardware Media Engine"
else:
    _default_media_root = os.path.expanduser("~/SonyCamera")
    PREFERRED_HW_ENCODER = "libx264"
    HW_ENCODER_LABEL = "CPU libx264"

DEFAULT_MEDIA_ROOT = _expand_path(
    os.environ.get("VIDEO_STUDIO_MEDIA_ROOT")
    or _CFG.get("media_root")
    or _default_media_root
)

DEFAULT_EXPORT_DIR = _expand_path(
    os.environ.get("VIDEO_STUDIO_EXPORT_DIR")
    or _CFG.get("export_dir")
    or os.path.join(DEFAULT_MEDIA_ROOT, "EditateVideo")
)

MODEL_CACHE_DIR = _expand_path(
    os.environ.get("VIDEO_STUDIO_MODELS_DIR")
    or _CFG.get("models_dir")
    or os.path.join(REPO_ROOT, "models")
)

QC_SCRATCH_DIR = _expand_path(
    os.environ.get("VIDEO_STUDIO_EXPORTS_DIR")
    or _CFG.get("qc_scratch_dir")
    or os.path.join(REPO_ROOT, "exports")
)

SFX_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "sfx")
WHISPER_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "whisper")
CUSTOM_FONTS_DIR = os.path.join(MODEL_CACHE_DIR, "fonts")


# ==============================================================================
# 4. CROSS-PLATFORM FFMPEG RESOLUTION
# ==============================================================================
def resolve_ffmpeg_exe():
    """Returns the best FFmpeg binary for the active OS.
    - Windows: keeps exact imageio-ffmpeg binary unless FFMPEG_EXE is explicitly set.
    - macOS: prefers Homebrew/system ARM64 ffmpeg (with native VideoToolbox + libx264),
             falling back to imageio-ffmpeg.
    """
    env_ff = os.environ.get("FFMPEG_EXE") or _CFG.get("ffmpeg_exe")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    if IS_MACOS:
        for cand in (
            shutil.which("ffmpeg"),
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
        ):
            if cand and os.path.isfile(cand):
                return cand

    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ==============================================================================
# 5. CROSS-PLATFORM FONT RESOLUTION (WITH FULL ROMANIAN DIACRITICS SUPPORT)
# ==============================================================================
_FONT_CANDIDATE_MAP_WIN = {
    "bahnschrift": [r"C:\Windows\Fonts\bahnschrift.ttf"],
    "segoe": [r"C:\Windows\Fonts\segoeui.ttf"],
    "segoe_bold": [r"C:\Windows\Fonts\segoeuib.ttf"],
    "georgia": [r"C:\Windows\Fonts\georgia.ttf"],
    "georgia_bold": [r"C:\Windows\Fonts\georgiab.ttf"],
    "calibri": [r"C:\Windows\Fonts\calibri.ttf"],
    "candara": [r"C:\Windows\Fonts\Candara.ttf"],
    "arial": [r"C:\Windows\Fonts\arial.ttf"],
}

_MAC_FONT_DIRS = [
    CUSTOM_FONTS_DIR,
    os.path.expanduser("~/Library/Fonts"),
    "/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/System/Library/Fonts",
]

_FONT_FILENAMES_MAC = {
    "segoe": ["segoeui.ttf", "Segoe UI.ttf", "Inter-Regular.ttf", "SFNS.ttf", "HelveticaNeue.ttc", "Arial.ttf"],
    "segoe_bold": ["segoeuib.ttf", "Segoe UI Bold.ttf", "Inter-Bold.ttf", "SFNS.ttf", "Arial Bold.ttf"],
    "bahnschrift": ["bahnschrift.ttf", "DIN Alternate Bold.ttf", "Avenir Next.ttc", "SFNS.ttf", "Arial.ttf"],
    "georgia": ["Georgia.ttf", "georgia.ttf", "Times New Roman.ttf"],
    "georgia_bold": ["Georgia Bold.ttf", "georgiab.ttf", "Times New Roman Bold.ttf"],
    "calibri": ["calibri.ttf", "Calibri.ttf", "Arial.ttf", "SFNS.ttf"],
    "candara": ["Candara.ttf", "candara.ttf", "Optima.ttc", "Arial.ttf"],
    "arial": ["Arial.ttf", "arial.ttf", "Helvetica.ttc"],
}


def resolve_font_path(font_key):
    """Resolves a studio font key ('segoe', 'georgia', 'bahnschrift', etc.) to an existing font file."""
    key = str(font_key or "").lower().strip()
    if not key:
        return None

    if IS_WINDOWS:
        for fp in _FONT_CANDIDATE_MAP_WIN.get(key, []):
            if os.path.exists(fp):
                return fp
        # Optional fallback to models/fonts
        for fn in _FONT_FILENAMES_MAC.get(key, []):
            cand = os.path.join(CUSTOM_FONTS_DIR, fn)
            if os.path.exists(cand):
                return cand
        return None

    # macOS / POSIX
    for fn in _FONT_FILENAMES_MAC.get(key, []):
        for d in _MAC_FONT_DIRS:
            cand = os.path.join(d, fn)
            if os.path.exists(cand):
                return cand
    return None


def get_studio_font_candidates(bold=True, family="sans"):
    """Returns ordered candidate font paths for the current OS."""
    if IS_WINDOWS:
        if family == "serif":
            return [
                r"C:\Windows\Fonts\georgiab.ttf" if bold else r"C:\Windows\Fonts\georgia.ttf",
                r"C:\Windows\Fonts\cambriab.ttf" if bold else r"C:\Windows\Fonts\cambria.ttc",
                r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
                r"C:\Windows\Fonts\segoeuib.ttf",
            ]
        return [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
        ]

    # macOS / POSIX
    keys = (
        ["georgia_bold", "georgia", "segoe_bold"]
        if (family == "serif" and bold)
        else (
            ["georgia", "segoe"]
            if family == "serif"
            else (["segoe_bold", "arial", "segoe"] if bold else ["segoe", "arial", "bahnschrift"])
        )
    )
    out = []
    for k in keys:
        p = resolve_font_path(k)
        if p and p not in out:
            out.append(p)
    return out


_ONNX_PROVIDERS_CACHE = None


def get_onnx_providers(prefer_npu=True):
    """Returns the optimal ordered ONNX Runtime ExecutionProvider list available on this machine.
    - Windows (Ryzen AI 7 350 / Radeon 860M): VitisAI (XDNA 2 NPU) -> DirectML (iGPU) -> CPU
    - macOS (Apple M5 / ANE): CoreML (Neural Engine) -> CPU
    - Other: CUDA -> ROCm -> CPU
    """
    global _ONNX_PROVIDERS_CACHE
    if _ONNX_PROVIDERS_CACHE is not None:
        return list(_ONNX_PROVIDERS_CACHE)
    try:
        import onnxruntime as ort
        avail = list(ort.get_available_providers() or [])
    except Exception:
        avail = []
    if IS_WINDOWS:
        order = (
            ["VitisAIExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            if prefer_npu
            else ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        )
    elif IS_MACOS:
        order = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    else:
        order = ["CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    chosen = [p for p in order if p in avail]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    _ONNX_PROVIDERS_CACHE = chosen
    return list(chosen)


def get_lemonade_url():
    """Optional local AMD Lemonade Server URL (e.g. http://localhost:8000) for XDNA 2 NPU Whisper."""
    url = str(os.environ.get("VIDEO_STUDIO_LEMONADE_URL") or _CFG.get("lemonade_url") or "").strip().rstrip("/")
    return url or None


def get_preferred_whisper_backend():
    """Returns the fastest available local Whisper backend for this OS/hardware."""
    if get_lemonade_url():
        return "lemonade_npu_api"
    if IS_MACOS:
        import importlib.util
        if importlib.util.find_spec("mlx_whisper") is not None:
            return "mlx_whisper"
    return "faster_whisper_cpu"


def get_platform_summary():
    """Returns a compact diagnostic dictionary for `doctor` and logging."""
    return {
        "os": PLATFORM_NAME,
        "is_windows": IS_WINDOWS,
        "is_macos": IS_MACOS,
        "arch": MACHINE_ARCH,
        "repo_root": REPO_ROOT,
        "media_root": DEFAULT_MEDIA_ROOT,
        "default_export_dir": DEFAULT_EXPORT_DIR,
        "models_dir": MODEL_CACHE_DIR,
        "qc_scratch_dir": QC_SCRATCH_DIR,
        "preferred_hw_encoder": PREFERRED_HW_ENCODER,
        "onnx_providers": get_onnx_providers(),
        "whisper_backend": get_preferred_whisper_backend(),
        "config_file_loaded": os.path.isfile(STUDIO_CONFIG_PATH),
    }
