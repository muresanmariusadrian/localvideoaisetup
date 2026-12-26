import os
import wave
import subprocess
import numpy as np

from media_ingest import get_ffmpeg_exe, inspect_media
from studio_platform import SFX_CACHE_DIR, WHISPER_CACHE_DIR

os.makedirs(SFX_CACHE_DIR, exist_ok=True)

SAMPLE_RATE = 48000


def _write_stereo_wav(path, left_f32, right_f32, sr=SAMPLE_RATE):
    """Writes normalized float32 stereo arrays (-1..1) to a 16-bit PCM WAV file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    left = np.clip(left_f32, -0.98, 0.98)
    right = np.clip(right_f32, -0.98, 0.98)
    stereo = np.empty((left.size * 2,), dtype=np.int16)
    stereo[0::2] = (left * 32767.0).astype(np.int16)
    stereo[1::2] = (right * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


def _synthesize_sfx(kind, duration_sec=0.45, sr=SAMPLE_RATE):
    """Synthesizes studio-grade stereo transition sound effects procedurally using SciPy/NumPy."""
    from scipy import signal
    n = max(int(round(duration_sec * sr)), int(0.2 * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    p = t / max(duration_sec, 1e-4)
    rng = np.random.default_rng(42)

    # Smooth bell envelope peaking around midpoint
    bell = np.sin(p * np.pi) ** 1.8

    if kind == "whip_whoosh":
        # Band-passed noise sweep + sub-whoosh with stereo pan (left -> right)
        noise = rng.standard_normal(n).astype(np.float32)
        b, a = signal.butter(3, [180.0 / (sr * 0.5), 2400.0 / (sr * 0.5)], btype="band")
        filtered = signal.lfilter(b, a, noise).astype(np.float32)
        # Doppler pitch sweep chirp
        chirp = signal.chirp(t, f0=95.0, f1=380.0, t1=duration_sec * 0.55, method="quadratic").astype(np.float32)
        mono = (filtered * 0.55 + chirp * 0.35) * bell
        pan = np.clip(p, 0.15, 0.85)
        left = mono * np.cos(pan * np.pi * 0.5) * 0.75
        right = mono * np.sin(pan * np.pi * 0.5) * 0.75
        return left, right

    # Default: "shimmer_glow" (warm cinematic chord swell for light_leak / luma_fade / crossfade)
    freqs = [220.0, 277.18, 329.63, 440.0, 659.25]  # A major warm shimmer
    chord = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        detune = 1.0 + (idx - 2) * 0.0015
        chord += np.sin(2.0 * np.pi * (f * detune) * t).astype(np.float32) * (0.22 / (1.0 + 0.25 * idx))
    noise = rng.standard_normal(n).astype(np.float32)
    b, a = signal.butter(2, [400.0 / (sr * 0.5), 2200.0 / (sr * 0.5)], btype="band")
    breeze = signal.lfilter(b, a, noise).astype(np.float32) * 0.12
    left = (chord + breeze) * bell * 0.65
    right = (np.roll(chord, 180) + breeze * 0.9) * bell * 0.65
    return left, right


def map_transition_to_sfx_kind(trans_type):
    """Maps any of the pro cinema transition types to an optional SFX profile."""
    t = str(trans_type or "").lower()
    if t.startswith("whip_pan"):
        return "whip_whoosh"
    return "shimmer_glow"


def analyze_audio_beats(audio_path, min_bpm=70.0, max_bpm=170.0):
    """Decodes an audio or video file via FFmpeg into mono 22.05kHz PCM and detects
    beat/onset timestamps and estimated BPM using spectral energy flux."""
    from scipy import signal
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    ffmpeg_exe = get_ffmpeg_exe()
    sr = 22050
    cmd = [
        ffmpeg_exe,
        "-i", audio_path,
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        "-f", "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or len(res.stdout) < 4096:
        raise RuntimeError(f"Could not decode audio stream from {audio_path}")

    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    duration_sec = round(samples.size / float(sr), 3)

    # Emphasize bass + mid kick/snare transients (40Hz - 2500Hz)
    b, a = signal.butter(2, [40.0 / (sr * 0.5), 2500.0 / (sr * 0.5)], btype="band")
    filtered = signal.lfilter(b, a, samples)

    hop = 256  # ~11.6 ms per frame
    n_frames = max(1, filtered.size // hop)
    framed = filtered[:n_frames * hop].reshape(n_frames, hop)
    energy = np.mean(framed ** 2, axis=1)
    flux = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
    # Smooth onset envelope
    win = np.hanning(9)
    win /= np.sum(win)
    onset_env = np.convolve(flux, win, mode="same")
    if np.max(onset_env) > 1e-9:
        onset_env = onset_env / np.max(onset_env)

    # Minimum distance between beats (~0.35s = 171 BPM max)
    min_dist = int(round(0.35 * sr / hop))
    peaks, props = signal.find_peaks(onset_env, height=0.18, distance=min_dist, prominence=0.08)
    beat_times = [round(float(pk * hop) / float(sr), 3) for pk in peaks]

    # Estimate BPM from median inter-beat interval
    if len(beat_times) >= 3:
        ibis = np.diff(beat_times)
        valid_ibis = ibis[(ibis >= 60.0 / max_bpm) & (ibis <= 60.0 / min_bpm)]
        med_ibi = float(np.median(valid_ibis)) if valid_ibis.size > 0 else float(np.median(ibis))
        bpm = round(60.0 / max(med_ibi, 0.25), 1)
    else:
        bpm = 120.0

    return {
        "path": os.path.abspath(audio_path),
        "duration_sec": duration_sec,
        "estimated_bpm": bpm,
        "beat_count": len(beat_times),
        "beats_sec": beat_times,
    }


def snap_clips_to_beats(clips, audio_path, audio_start_sec=0.0, target_clip_dur=2.0, min_dur=1.1, max_dur=4.5):
    """Adjusts each clip's `duration_sec` so clip transitions align to musical beats in `audio_path`.
    Returns (updated_clips, beat_info_dict)."""
    if not clips or not audio_path or not os.path.exists(audio_path):
        return clips, None

    beat_info = analyze_audio_beats(audio_path)
    beats = [round(b - float(audio_start_sec), 3) for b in beat_info.get("beats_sec", []) if b >= float(audio_start_sec)]
    if len(beats) < 2:
        # Synthesize uniform beat grid from estimated BPM
        bpm = float(beat_info.get("estimated_bpm", 120.0)) or 120.0
        step = 60.0 / bpm
        beats = [round(i * step, 3) for i in range(1, 200)]

    cursor = 0.0
    updated = []
    for idx, c in enumerate(clips):
        clip = dict(c)
        tr = clip.get("transition_to_next")
        if isinstance(tr, str):
            raw_t = tr.strip().lower()
            tr_dur = 0.0 if raw_t in ("none", "cut", "hard_cut", "") else 0.45
        elif isinstance(tr, dict):
            raw_t = str(tr.get("type", "none") or "none").strip().lower()
            tr_dur = 0.0 if raw_t in ("none", "cut", "hard_cut", "") else float(tr.get("duration_sec", 0.45))
        else:
            tr_dur = 0.0
        overlap_out = tr_dur if idx < len(clips) - 1 else 0.0

        desired_dur = float(clip.get("duration_sec") or target_clip_dur)
        # Clamp video clips to available trimmed source duration
        try:
            meta = inspect_media(clip["path"], detect_focus=False)
            if meta.get("media_type") == "video" and meta.get("duration_sec", 0) > 0:
                avail = max(float(meta["duration_sec"]) - float(clip.get("start_sec", 0.0)), min_dur)
                max_allowed = min(max_dur, avail)
            else:
                max_allowed = max_dur
        except Exception:
            max_allowed = max_dur

        desired_cut = cursor + max(min(desired_dur, max_allowed), min_dur) - overlap_out * 0.5
        # Find nearest beat within [cursor + min_dur - overlap_out*0.5, cursor + max_allowed - overlap_out*0.5]
        lo = cursor + min_dur - overlap_out * 0.5
        hi = cursor + max_allowed - overlap_out * 0.5
        candidates = [b for b in beats if lo <= b <= hi]
        if candidates:
            cut_t = min(candidates, key=lambda b: abs(b - desired_cut))
        else:
            cut_t = desired_cut

        new_dur = round(max(min_dur, min(max_allowed, (cut_t - cursor) + overlap_out * 0.5)), 2)
        clip["duration_sec"] = new_dur
        cursor += max(new_dur - overlap_out, 0.5)
        updated.append(clip)

    return updated, beat_info


def _build_atempo_chain(speed_factor):
    """Builds a valid FFmpeg atempo filter chain for any speed_factor in (0.1..10.0]."""
    spd = float(speed_factor)
    if abs(spd - 1.0) <= 0.01:
        return None
    stages = []
    while spd > 2.0:
        stages.append("atempo=2.0")
        spd /= 2.0
    while spd < 0.5:
        stages.append("atempo=0.5")
        spd /= 0.5
    if abs(spd - 1.0) > 0.005 or not stages:
        stages.append(f"atempo={spd:.4f}")
    return ",".join(stages)


def decode_stereo_pcm(media_path, sr=SAMPLE_RATE, start_sec=0.0, duration_sec=None, speed_factor=1.0):
    """Decodes an audio or video file's audio stream directly into (left_f32, right_f32) numpy arrays at `sr` Hz.
    Supports lossless direct trim from original camera files (avoiding double lossy AAC compression).
    Returns (None, None) if the file has no audio stream."""
    if not media_path or not os.path.exists(media_path):
        return None, None

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [ffmpeg_exe]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    # Place -t BEFORE -i so input source duration is trimmed cleanly before atempo scaling
    if duration_sec is not None and duration_sec > 0:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += ["-i", media_path, "-vn"]
    atempo = _build_atempo_chain(speed_factor)
    if atempo:
        cmd += ["-af", atempo]
    cmd += [
        "-ac", "2",
        "-ar", str(sr),
        "-f", "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or len(res.stdout) < 4:
        return None, None

    raw_i16 = np.frombuffer(res.stdout, dtype=np.int16)
    n_pairs = raw_i16.size // 2
    if n_pairs < 1:
        return None, None
    stereo = raw_i16[: n_pairs * 2].reshape(n_pairs, 2)
    scale = np.float32(1.0 / 32768.0)
    left = stereo[:, 0].astype(np.float32) * scale
    right = stereo[:, 1].astype(np.float32) * scale
    return left, right


def synthesize_mechanical_keyboard_sfx(duration_sec, sr=SAMPLE_RATE, chars=None, seed=42):
    """Synthesizes a crisp, realistic tactile mechanical keyboard typing sequence (thocky keycap
    bottom-out + tactile switch click + subtle return upstroke + spacebar thump + natural stereo width)."""
    n_total = max(int(round(duration_sec * sr)), sr // 4)
    out_l = np.zeros(n_total, dtype=np.float32)
    out_r = np.zeros(n_total, dtype=np.float32)
    rng = np.random.default_rng(int(seed))

    est_keys = int(chars) if chars else max(4, int(round(duration_sec * 10.5)))
    # Leave a tiny 60ms margin at start and 120ms tail at end
    usable_dur = max(duration_sec - 0.18, 0.20)
    avg_step = usable_dur / float(max(est_keys, 1))
    times = []
    t_cur = 0.04
    for k in range(est_keys):
        times.append(t_cur)
        jitter = float(rng.uniform(0.68, 1.32))
        t_cur += avg_step * jitter
        if t_cur > duration_sec - 0.10:
            break

    key_len = int(0.055 * sr)
    tk = np.arange(key_len, dtype=np.float32) / float(sr)

    for idx_k, t_hit in enumerate(times):
        is_space = (idx_k > 0 and (idx_k % 6 == 0))
        is_enter = (idx_k == len(times) - 1 and len(times) >= 5)

        # 1. Tactile click transient (sharp high-frequency impulse)
        noise = rng.standard_normal(key_len).astype(np.float32)
        click_env = np.exp(-tk / (0.0022 if not is_space else 0.0032))
        click_f = float(rng.uniform(3100.0, 4600.0))
        click = (noise * 0.55 + np.sin(2.0 * np.pi * click_f * tk) * 0.45) * click_env * 0.50

        # 2. Keycap bottom-out "thock" (woody low-mid body resonance)
        thock_f1 = float(rng.uniform(340.0, 480.0)) if (is_space or is_enter) else float(rng.uniform(520.0, 760.0))
        thock_f2 = float(rng.uniform(1150.0, 1650.0))
        thock_env = np.exp(-tk / (0.016 if (is_space or is_enter) else 0.011))
        thock = (
            np.sin(2.0 * np.pi * thock_f1 * tk) * 0.65
            + np.sin(2.0 * np.pi * thock_f2 * tk) * 0.35
        ) * thock_env * (0.72 if (is_space or is_enter) else 0.55)

        # 3. Subtle keycap upstroke return ~26ms later
        up_delay = int(rng.uniform(0.022, 0.032) * sr)
        up = np.zeros(key_len, dtype=np.float32)
        if up_delay < key_len - 16:
            tu = tk[: key_len - up_delay]
            up_env = np.exp(-tu / 0.004)
            up_f = float(rng.uniform(2200.0, 3200.0))
            up[up_delay:] = (rng.standard_normal(tu.size).astype(np.float32) * 0.4 + np.sin(2.0 * np.pi * up_f * tu) * 0.6) * up_env * 0.16

        vel = float(rng.uniform(0.75, 1.08)) * (1.15 if is_enter else 1.0)
        sig = (click + thock + up) * vel

        pan = float(rng.uniform(-0.32, 0.32))
        g_l = np.sqrt(0.5 * (1.0 - pan))
        g_r = np.sqrt(0.5 * (1.0 + pan))

        i0 = int(round(t_hit * sr))
        i1 = min(n_total, i0 + key_len)
        seg_n = i1 - i0
        if seg_n > 0:
            out_l[i0:i1] += sig[:seg_n] * g_l
            out_r[i0:i1] += sig[:seg_n] * g_r

    peak = max(float(np.max(np.abs(out_l))), float(np.max(np.abs(out_r))), 1e-6)
    if peak > 0.85:
        out_l *= 0.85 / peak
        out_r *= 0.85 / peak
    return out_l, out_r


AUDIO_MODELS_DIR = os.path.join(os.path.dirname(WHISPER_CACHE_DIR), "audio")
RNNOISE_MODEL_PATH = os.path.join(AUDIO_MODELS_DIR, "rnnoise_bd.rnnn")
RNNOISE_MODEL_URL = "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/beguiling-drafter-2018-08-30/bd.rnnn"
VOICE_ENHANCE_MODES = ("ai_studio", "voice_isolation", "dji_studio", "subtle", "none")


def ensure_rnnoise_model(allow_download=True):
    """Returns path to the local ~300KB RNNoise GRU neural voice-isolation model,
    auto-downloading it once if missing (returns None gracefully when offline)."""
    if os.path.exists(RNNOISE_MODEL_PATH) and os.path.getsize(RNNOISE_MODEL_PATH) > 10000:
        return RNNOISE_MODEL_PATH
    if not allow_download:
        return None
    try:
        import urllib.request
        os.makedirs(AUDIO_MODELS_DIR, exist_ok=True)
        tmp_path = RNNOISE_MODEL_PATH + ".tmp"
        urllib.request.urlretrieve(RNNOISE_MODEL_URL, tmp_path)
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 10000:
            os.replace(tmp_path, RNNOISE_MODEL_PATH)
            return RNNOISE_MODEL_PATH
    except Exception:
        pass
    return None


_FFMPEG_FILTER_CACHE = {}


def _ffmpeg_has_filter(filter_name):
    if filter_name in _FFMPEG_FILTER_CACHE:
        return _FFMPEG_FILTER_CACHE[filter_name]
    try:
        res = subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        txt = (res.stdout or "") + (res.stderr or "")
        found = f" {filter_name} " in txt
    except Exception:
        found = False
    _FFMPEG_FILTER_CACHE[filter_name] = found
    return found


def escape_ffmpeg_filter_path(path):
    """Escapes a filesystem path for FFmpeg filter options (handles Windows drive colons and apostrophes)."""
    p = os.path.abspath(path).replace("\\", "/")
    p = p.replace(":", "\\:").replace("'", r"'\''")
    return f"'{p}'"


def build_voice_enhance_filter(voice_enhance, allow_download=True):
    """Returns an FFmpeg audio filter chain for dialogue enhancement / local neural voice isolation:
    - 'ai_studio': RNNoise GRU neural denoising (mix=0.82) + studio EQ + gentle compression (recommended)
    - 'voice_isolation': aggressive RNNoise (mix=0.95) + residual afftdn + clarity EQ (noisy rooms/streets)
    - 'dji_studio' (or True): classic EQ + de-ess + compressor for clean indoor DJI Mic 2 dialogue
    - 'subtle': light highpass + presence + gentle compression
    - None / False / 'none': disabled."""
    if not voice_enhance:
        return None
    mode = "dji_studio" if voice_enhance is True else str(voice_enhance).strip().lower()
    if mode in ("none", "off", "false", "0"):
        return None
    if mode == "subtle":
        return (
            "highpass=f=75:poles=2,"
            "equalizer=f=380:t=q:w=1.4:g=-1.0,"
            "equalizer=f=3400:t=q:w=1.4:g=1.2,"
            "acompressor=threshold=-22dB:ratio=1.8:attack=15:release=150:makeup=1"
        )
    if mode in ("ai_studio", "voice_isolation", "neural", "isolate"):
        rnn_path = ensure_rnnoise_model(allow_download=allow_download) if _ffmpeg_has_filter("arnndn") else None
        if mode in ("voice_isolation", "isolate"):
            denoise_stage = (
                f"arnndn=m={escape_ffmpeg_filter_path(rnn_path)}:mix=0.95,afftdn=nf=-28:tn=1"
                if rnn_path else "afftdn=nf=-24:tn=1"
            )
            return (
                "highpass=f=85:poles=2,"
                f"{denoise_stage},"
                "equalizer=f=240:t=q:w=1.3:g=-1.4,"
                "equalizer=f=380:t=q:w=1.4:g=-1.8,"
                "equalizer=f=3400:t=q:w=1.3:g=1.8,"
                "equalizer=f=7200:t=q:w=2.0:g=-1.6,"
                "acompressor=threshold=-20dB:ratio=2.4:attack=12:release=140:makeup=2"
            )
        # ai_studio: natural neural isolation (mix=0.82 keeps natural breath/presence) + studio polish
        denoise_stage = (
            f"arnndn=m={escape_ffmpeg_filter_path(rnn_path)}:mix=0.82"
            if rnn_path else "afftdn=nf=-26:tn=1"
        )
        return (
            "highpass=f=80:poles=2,"
            f"{denoise_stage},"
            "equalizer=f=180:t=q:w=1.2:g=1.5,"
            "equalizer=f=380:t=q:w=1.4:g=-1.6,"
            "equalizer=f=3400:t=q:w=1.3:g=1.8,"
            "equalizer=f=7200:t=q:w=2.0:g=-1.6,"
            "acompressor=threshold=-20dB:ratio=2.3:attack=12:release=140:makeup=2"
        )
    # Default: "dji_studio"
    return (
        "highpass=f=80:poles=2,"
        "equalizer=f=180:t=q:w=1.2:g=1.8,"
        "equalizer=f=380:t=q:w=1.4:g=-1.5,"
        "equalizer=f=3400:t=q:w=1.3:g=1.8,"
        "equalizer=f=7200:t=q:w=2.0:g=-1.6,"
        "acompressor=threshold=-20dB:ratio=2.4:attack=12:release=140:makeup=2"
    )


def process_voice_stem_ffmpeg(voice_l, voice_r, voice_enhance, sr=SAMPLE_RATE):
    """Applies `voice_enhance` (including local RNNoise neural voice isolation) strictly to the
    dialogue voice stem BEFORE music and keyboard SFX are mixed. Pipes raw f32le directly
    through a single FFmpeg process (zero temp WAV files, zero int16 quantization loss)."""
    af_chain = build_voice_enhance_filter(voice_enhance)
    if not af_chain or voice_l is None or voice_l.size == 0:
        return voice_l, voice_r

    ffmpeg_exe = get_ffmpeg_exe()
    n_samples = int(voice_l.size)
    interleaved = np.empty((n_samples, 2), dtype=np.float32)
    interleaved[:, 0] = voice_l
    interleaved[:, 1] = voice_r
    raw_in = interleaved.tobytes()

    def _run_chain(chain_str):
        cmd = [
            ffmpeg_exe, "-hide_banner", "-loglevel", "error",
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
            "-af", chain_str,
            "-ar", str(sr), "-ac", "2", "-f", "f32le", "pipe:1",
        ]
        return subprocess.run(cmd, input=raw_in, capture_output=True)

    res = _run_chain(af_chain)
    if (res.returncode != 0 or len(res.stdout) < 8) and "arnndn=" in af_chain:
        import sys
        print("  [warn] arnndn filter failed; falling back to dji_studio voice polish.", file=sys.stderr, flush=True)
        fallback_chain = build_voice_enhance_filter("dji_studio", allow_download=False)
        res = _run_chain(fallback_chain)
    if res.returncode != 0 or len(res.stdout) < 8:
        return voice_l, voice_r

    out_f32 = np.frombuffer(res.stdout, dtype=np.float32)
    n_out = out_f32.size // 2
    if n_out < 1:
        return voice_l, voice_r
    out_st = out_f32[: n_out * 2].reshape(n_out, 2)
    out_l = out_st[:, 0].copy()
    out_r = out_st[:, 1].copy()
    if n_out >= n_samples:
        return out_l[:n_samples], out_r[:n_samples]
    pad = n_samples - n_out
    return (
        np.pad(out_l, (0, pad), mode="constant"),
        np.pad(out_r, (0, pad), mode="constant"),
    )


def apply_jl_cuts_to_audio_segments(clip_audio_segments):
    """Applies per-clip J-cut (`j_cut_sec`: audio leads visual cut) and L-cut (`l_cut_sec`:
    audio trails visual cut) offsets to primary clip audio segments without modifying the caller's list."""
    if not clip_audio_segments:
        return []
    out = [dict(s) for s in clip_audio_segments]
    # Primary clip indices (exclude broll / composite layers)
    primary_indices = [i for i, s in enumerate(out) if not s.get("is_broll") and isinstance(s.get("clip_index"), int)]

    for pos, idx in enumerate(primary_indices):
        seg = out[idx]
        speed = max(float(seg.get("speed_factor", 1.0) or 1.0), 0.1)
        src_start = max(0.0, float(seg.get("source_start_sec", 0.0) or 0.0))
        tl_start = max(0.0, float(seg.get("timeline_start_sec", 0.0) or 0.0))
        tl_dur = max(0.0, float(seg.get("timeline_dur_sec", 0.0) or 0.0))
        src_dur = seg.get("source_duration_sec", None)
        src_total = seg.get("source_total_duration_sec", None)

        # J-cut: audio starts earlier than visual cut (pre-laps over previous clip)
        j_req = max(0.0, float(seg.get("j_cut_sec", 0.0) or 0.0))
        if j_req > 0.01 and pos > 0:
            max_j_by_src = src_start / speed
            actual_j = min(j_req, tl_start, max_j_by_src)
            if actual_j > 0.01:
                seg["source_start_sec"] = round(max(0.0, src_start - actual_j * speed), 4)
                if src_dur is not None:
                    seg["source_duration_sec"] = round(float(src_dur) + actual_j * speed, 4)
                    src_dur = seg["source_duration_sec"]
                seg["timeline_start_sec"] = round(max(0.0, tl_start - actual_j), 4)
                seg["timeline_dur_sec"] = round(tl_dur + actual_j, 4)
                seg["fade_in_sec"] = max(float(seg.get("fade_in_sec", 0.0) or 0.0), min(actual_j, 0.18))
                seg["applied_j_cut_sec"] = round(actual_j, 3)
                tl_start = seg["timeline_start_sec"]
                tl_dur = seg["timeline_dur_sec"]
                src_start = seg["source_start_sec"]
                prev_seg = out[primary_indices[pos - 1]]
                prev_seg["fade_out_sec"] = max(float(prev_seg.get("fade_out_sec", 0.0) or 0.0), min(actual_j, 0.35))

        # L-cut: audio trails past visual cut (continues under next clip)
        l_req = max(0.0, float(seg.get("l_cut_sec", 0.0) or 0.0))
        if l_req > 0.01 and pos < len(primary_indices) - 1:
            actual_l = l_req
            eff_src_dur = float(src_dur) if src_dur is not None else (tl_dur * speed)
            if src_total is not None:
                avail_src = max(0.0, float(src_total) - (src_start + eff_src_dur))
                actual_l = min(actual_l, avail_src / speed)
            if actual_l > 0.01:
                if src_dur is not None:
                    seg["source_duration_sec"] = round(float(src_dur) + actual_l * speed, 4)
                seg["timeline_dur_sec"] = round(tl_dur + actual_l, 4)
                seg["fade_out_sec"] = max(float(seg.get("fade_out_sec", 0.0) or 0.0), min(actual_l, 0.25))
                seg["applied_l_cut_sec"] = round(actual_l, 3)
                next_seg = out[primary_indices[pos + 1]]
                next_seg["fade_in_sec"] = max(float(next_seg.get("fade_in_sec", 0.0) or 0.0), min(actual_l, 0.25))

    return out


def build_timeline_master_audio(
    clip_audio_segments,
    transition_log,
    audio_cfg,
    total_duration_sec,
    output_wav_path,
    enable_sfx=True,
    sfx_volume=0.36,
    audio_mutes=None,
    sfx_events=None,
    voice_enhance=False,
):
    """Builds a frame-accurate master stereo WAV combining:
    1. Native audio from all video clips in the timeline (with J/L-cuts & raised-cosine crossfades),
    2. Synthesized studio transition SFX hits, and
    3. Optional external background music (with smooth auto-ducking under video clip dialogue).
    Returns True if any audio was written, False if completely silent."""
    total_samples = max(int(round(total_duration_sec * SAMPLE_RATE)), SAMPLE_RATE // 2)
    voice_l = np.zeros(total_samples, dtype=np.float32)
    voice_r = np.zeros(total_samples, dtype=np.float32)
    has_clip_audio = False

    # 1. Mix native video clip audio with J/L-cuts and smooth transition crossfades
    resolved_segments = apply_jl_cuts_to_audio_segments(clip_audio_segments)
    for seg in resolved_segments:
        if seg.get("mute", False):
            continue
        vol = float(seg.get("volume", 1.0))
        if vol <= 0.001:
            continue
        src_path = seg.get("source_path") or seg.get("norm_path")
        src_start = float(seg.get("source_start_sec", 0.0)) if seg.get("source_path") else 0.0
        src_dur = seg.get("source_duration_sec", None) if seg.get("source_path") else None
        src_speed = float(seg.get("speed_factor", 1.0)) if seg.get("source_path") else 1.0
        l_arr, r_arr = decode_stereo_pcm(
            src_path,
            sr=SAMPLE_RATE,
            start_sec=src_start,
            duration_sec=src_dur,
            speed_factor=src_speed,
        )
        if l_arr is None or l_arr.size == 0:
            continue

        start_sec = float(seg.get("timeline_start_sec", 0.0))
        dur_sec = float(seg.get("timeline_dur_sec", l_arr.size / float(SAMPLE_RATE)))
        fade_in_sec = float(seg.get("fade_in_sec", 0.0))
        fade_out_sec = float(seg.get("fade_out_sec", 0.0))

        target_len = min(l_arr.size, int(round(dur_sec * SAMPLE_RATE)))
        if target_len <= 0:
            continue
        l_seg = l_arr[:target_len] * vol
        r_seg = r_arr[:target_len] * vol

        # Raised-cosine fade-in (matches incoming transition overlap)
        fi_n = min(int(round(fade_in_sec * SAMPLE_RATE)), target_len // 2)
        if fi_n > 16:
            curve_in = np.sin(np.linspace(0.0, np.pi * 0.5, fi_n, dtype=np.float32)) ** 2
            l_seg[:fi_n] *= curve_in
            r_seg[:fi_n] *= curve_in
        else:
            # Tiny 10ms anti-click micro-fade
            micro = min(int(0.010 * SAMPLE_RATE), target_len // 4)
            if micro > 4:
                c_m = np.linspace(0.0, 1.0, micro, dtype=np.float32)
                l_seg[:micro] *= c_m
                r_seg[:micro] *= c_m

        # Raised-cosine fade-out (matches outgoing transition overlap)
        fo_n = min(int(round(fade_out_sec * SAMPLE_RATE)), target_len // 2)
        if fo_n > 16:
            curve_out = np.cos(np.linspace(0.0, np.pi * 0.5, fo_n, dtype=np.float32)) ** 2
            l_seg[-fo_n:] *= curve_out
            r_seg[-fo_n:] *= curve_out
        else:
            micro = min(int(0.010 * SAMPLE_RATE), target_len // 4)
            if micro > 4:
                c_m = np.linspace(1.0, 0.0, micro, dtype=np.float32)
                l_seg[-micro:] *= c_m
                r_seg[-micro:] *= c_m

        idx0 = max(0, int(round(start_sec * SAMPLE_RATE)))
        idx1 = min(total_samples, idx0 + target_len)
        copy_n = idx1 - idx0
        if copy_n > 0:
            voice_l[idx0:idx1] += l_seg[:copy_n]
            voice_r[idx0:idx1] += r_seg[:copy_n]
            has_clip_audio = True

    # 1b. Apply smooth raised-cosine voice mutes (e.g. muting off-camera interviewer questions)
    #     Blends a subtle -54 dB warm room-tone floor inside muted windows so headphones never hear an abrupt vacuum.
    if has_clip_audio and audio_mutes:
        rng_rt = np.random.default_rng(4207)
        for m in audio_mutes:
            m_start = max(0.0, float(m.get("start_sec", 0.0)))
            m_end = min(total_duration_sec, float(m.get("end_sec", m_start)))
            m_fade = max(0.015, float(m.get("fade_sec", 0.08)))
            hard_zero = bool(m.get("hard_zero", False))
            rt_db = float(m.get("room_tone_db", -54.0) if m.get("room_tone_db") is not None else -54.0)
            if m_end <= m_start:
                continue
            i0 = max(0, int(round(m_start * SAMPLE_RATE)))
            i1 = min(total_samples, int(round(m_end * SAMPLE_RATE)))
            fn = min(int(round(m_fade * SAMPLE_RATE)), max((i1 - i0) // 2, 1))
            # Fade down into mute
            f_dn_start = max(0, i0 - fn // 2)
            f_dn_end = min(total_samples, f_dn_start + fn)
            if f_dn_end > f_dn_start:
                c_dn = np.cos(np.linspace(0.0, np.pi * 0.5, f_dn_end - f_dn_start, dtype=np.float32)) ** 2
                voice_l[f_dn_start:f_dn_end] *= c_dn
                voice_r[f_dn_start:f_dn_end] *= c_dn
            # Interior: silent or subtle warm room-tone bed
            z0 = f_dn_end
            f_up_end = min(total_samples, i1 + fn // 2)
            f_up_start = max(z0, f_up_end - fn)
            if f_up_start > z0:
                if hard_zero or rt_db <= -80.0:
                    voice_l[z0:f_up_start] = 0.0
                    voice_r[z0:f_up_start] = 0.0
                else:
                    n_rt = f_up_start - z0
                    rt_amp = float(10.0 ** (rt_db / 20.0))
                    # Gentle 1-pole low-passed pink-ish room tone (~250 Hz rolloff)
                    raw_n = rng_rt.standard_normal(n_rt).astype(np.float32)
                    k_lp = np.ones(16, dtype=np.float32) / 16.0
                    warm = np.convolve(raw_n, k_lp, mode="same")
                    std_w = float(np.std(warm))
                    if std_w > 1e-6:
                        warm *= (rt_amp / std_w)
                    voice_l[z0:f_up_start] = warm
                    voice_r[z0:f_up_start] = warm
            # Fade back up out of mute
            if f_up_end > f_up_start:
                c_up = np.sin(np.linspace(0.0, np.pi * 0.5, f_up_end - f_up_start, dtype=np.float32)) ** 2
                voice_l[f_up_start:f_up_end] *= c_up
                voice_r[f_up_start:f_up_end] *= c_up

    # 1c. Apply voice_enhance (including local RNNoise neural voice isolation) strictly to the voice stem
    #     so background music and mechanical keyboard SFX are never suppressed or distorted.
    if has_clip_audio and voice_enhance:
        voice_l, voice_r = process_voice_stem_ffmpeg(voice_l, voice_r, voice_enhance, sr=SAMPLE_RATE)

    # 2. Mix synthesized transition SFX & custom timed SFX events (e.g. mechanical keyboard)
    sfx_l = np.zeros(total_samples, dtype=np.float32)
    sfx_r = np.zeros(total_samples, dtype=np.float32)
    has_sfx = False
    if sfx_events:
        real_kb_wav = os.path.join(SFX_CACHE_DIR, "mechanical_keyboard_real.wav")
        for ev_idx, ev in enumerate(sfx_events):
            ev_type = str(ev.get("type", "mechanical_keyboard")).lower().strip()
            ev_start = max(0.0, float(ev.get("start_sec", 0.0)))
            ev_dur = max(0.15, float(ev.get("duration_sec", 1.5)))
            ev_vol = float(ev.get("volume", 0.65))
            src_off = float(ev.get("source_offset_sec", 0.0))
            if ev_type == "mechanical_keyboard" and os.path.exists(real_kb_wav):
                l_s, r_s = decode_stereo_pcm(real_kb_wav, sr=SAMPLE_RATE, start_sec=src_off, duration_sec=ev_dur)
                if (l_s is None or l_s.size == 0) and src_off > 0.0:
                    l_s, r_s = decode_stereo_pcm(real_kb_wav, sr=SAMPLE_RATE, start_sec=0.0, duration_sec=ev_dur)
                if l_s is None or l_s.size == 0:
                    l_s, r_s = synthesize_mechanical_keyboard_sfx(
                        duration_sec=ev_dur, sr=SAMPLE_RATE, chars=ev.get("chars"), seed=42 + ev_idx * 17
                    )
                if l_s is not None and l_s.size > 0:
                    # Smooth 35ms fade-in and 140ms fade-out so typing starts/stops naturally
                    fi_n = min(int(0.035 * SAMPLE_RATE), l_s.size // 4)
                    fo_n = min(int(0.140 * SAMPLE_RATE), l_s.size // 3)
                    if fi_n > 4:
                        c_in = np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
                        l_s[:fi_n] *= c_in
                        r_s[:fi_n] *= c_in
                    if fo_n > 4:
                        c_out = np.linspace(1.0, 0.0, fo_n, dtype=np.float32)
                        l_s[-fo_n:] *= c_out
                        r_s[-fo_n:] *= c_out
            elif ev_type == "mechanical_keyboard":
                l_s, r_s = synthesize_mechanical_keyboard_sfx(
                    duration_sec=ev_dur,
                    sr=SAMPLE_RATE,
                    chars=ev.get("chars"),
                    seed=42 + ev_idx * 17,
                )
            elif ev.get("path") and os.path.exists(ev.get("path")):
                l_s, r_s = decode_stereo_pcm(ev.get("path"), sr=SAMPLE_RATE, start_sec=src_off, duration_sec=ev_dur)
            else:
                continue
            if l_s is None or l_s.size == 0:
                continue
            idx0 = max(0, int(round(ev_start * SAMPLE_RATE)))
            idx1 = min(total_samples, idx0 + l_s.size)
            seg_len = idx1 - idx0
            if seg_len > 0:
                sfx_l[idx0:idx1] += l_s[:seg_len] * ev_vol
                sfx_r[idx0:idx1] += r_s[:seg_len] * ev_vol
                has_sfx = True
    if enable_sfx and transition_log:
        for tr in transition_log:
            t_type = tr.get("type", "crossfade")
            start_sec = float(tr.get("start_sec", 0.0))
            dur_sec = max(float(tr.get("duration_sec", 0.45)), 0.25)
            sfx_kind = map_transition_to_sfx_kind(t_type)
            l_s, r_s = _synthesize_sfx(sfx_kind, duration_sec=dur_sec, sr=SAMPLE_RATE)
            idx0 = max(0, int(round(start_sec * SAMPLE_RATE)))
            idx1 = min(total_samples, idx0 + l_s.size)
            seg_len = idx1 - idx0
            if seg_len > 0:
                sfx_l[idx0:idx1] += l_s[:seg_len] * float(sfx_volume)
                sfx_r[idx0:idx1] += r_s[:seg_len] * float(sfx_volume)
                has_sfx = True

    # 3. Mix external background music with optional auto-ducking under video clip audio
    mus_l = np.zeros(total_samples, dtype=np.float32)
    mus_r = np.zeros(total_samples, dtype=np.float32)
    has_music = False
    if isinstance(audio_cfg, dict) and audio_cfg.get("path") and os.path.exists(audio_cfg.get("path", "")):
        m_start = float(audio_cfg.get("start_sec", 0.0))
        m_vol = float(audio_cfg.get("volume", 0.75 if has_clip_audio else 0.90))
        fade_out_sec = float(audio_cfg.get("fade_out_sec", 1.2))
        auto_duck = bool(audio_cfg.get("duck_under_video_audio", True))

        ml, mr = decode_stereo_pcm(audio_cfg["path"], sr=SAMPLE_RATE, start_sec=m_start, duration_sec=total_duration_sec + 1.0)
        if ml is not None and ml.size > 0:
            copy_n = min(total_samples, ml.size)
            mus_l[:copy_n] = ml[:copy_n] * m_vol
            mus_r[:copy_n] = mr[:copy_n] * m_vol

            if auto_duck and has_clip_audio:
                # O(N) smooth speech envelope over ~180ms window (3000x faster than direct np.convolve)
                win_len = max(1, int(0.18 * SAMPLE_RATE))
                voice_energy = np.abs(voice_l) + np.abs(voice_r)
                try:
                    from scipy.ndimage import uniform_filter1d
                    env = uniform_filter1d(voice_energy, size=win_len, mode="nearest")
                except Exception:
                    cs = np.cumsum(np.pad(voice_energy, (win_len // 2, win_len - 1 - win_len // 2), mode="edge"))
                    env = (cs[win_len:] - np.concatenate(([0.0], cs[:-win_len - 1]))) / float(win_len)
                duck_gain = np.clip(1.0 - (env * 4.5), 0.25, 1.0).astype(np.float32)
                mus_l *= duck_gain
                mus_r *= duck_gain

            fo_n = min(int(round(fade_out_sec * SAMPLE_RATE)), total_samples // 2)
            if fo_n > 16:
                f_curve = np.linspace(1.0, 0.0, fo_n, dtype=np.float32)
                mus_l[-fo_n:] *= f_curve
                mus_r[-fo_n:] *= f_curve
            has_music = True

    if not has_clip_audio and not has_sfx and not has_music:
        return False

    mix_l = voice_l + sfx_l + mus_l
    mix_r = voice_r + sfx_r + mus_r

    # True threshold soft-knee limiter (100% transparent below 0.80, smoothly limits peaks above 0.80 to <= 0.94)
    def _soft_limit(x, thresh=0.80, ceiling=0.94):
        ax = np.abs(x)
        over = ax > thresh
        if not np.any(over):
            return x
        out = x.copy()
        head = ceiling - thresh
        out[over] = np.sign(x[over]) * (thresh + head * np.tanh((ax[over] - thresh) / head))
        return out

    mix_l = _soft_limit(mix_l)
    mix_r = _soft_limit(mix_r)

    _write_stereo_wav(output_wav_path, mix_l, mix_r, sr=SAMPLE_RATE)
    return True


# ==============================================================================
# ROMANIAN SPEECH-TO-TEXT (WHISPER) & SUBTITLE (.SRT / TIMELINE) ENGINE
# ==============================================================================

os.makedirs(WHISPER_CACHE_DIR, exist_ok=True)
_WHISPER_MODELS = {}


def unload_whisper_models():
    """Frees cached faster-whisper models (~1.5-2.2 GB RAM) before heavy 4K rendering or visual indexing."""
    global _WHISPER_MODELS
    if _WHISPER_MODELS:
        _WHISPER_MODELS.clear()
        import gc
        gc.collect()


def normalize_romanian_diacritics(text):
    """Normalizes legacy cedilla ș/ț (ş/ţ) to standard modern Romanian comma-below characters (ș/ț)."""
    if not text:
        return ""
    replacements = {
        "\u015f": "\u0219",  # ş -> ș
        "\u015e": "\u0218",  # Ş -> Ș
        "\u0163": "\u021b",  # ţ -> ț
        "\u0162": "\u021a",  # Ţ -> Ț
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.strip()


def format_srt_timestamp(seconds):
    """Formats float seconds into standard SRT timestamp 'HH:MM:SS,mmm'."""
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hrs = ms_total // 3_600_000
    ms_total %= 3_600_000
    mins = ms_total // 60_000
    ms_total %= 60_000
    secs = ms_total // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt_file(subtitles, srt_path):
    """Writes a list of subtitle dicts [{'start_sec', 'end_sec', 'text'}] to a UTF-8 .srt file."""
    os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
    lines = []
    out_idx = 0
    for sub in subtitles:
        t0 = format_srt_timestamp(sub.get("start_sec", 0.0))
        t1 = format_srt_timestamp(sub.get("end_sec", 2.0))
        txt = normalize_romanian_diacritics(sub.get("text", ""))
        if not txt:
            continue
        out_idx += 1
        lines.append(f"{out_idx}\n{t0} --> {t1}\n{txt}\n")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return srt_path


def parse_srt_file(srt_path):
    """Parses a standard UTF-8 .srt file into [{'start_sec', 'end_sec', 'text'}]."""
    import re
    if not srt_path or not os.path.exists(srt_path):
        return []
    with open(srt_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    blocks = re.split(r"\n\s*\n", content.strip())
    cues = []
    time_re = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
    )
    for b in blocks:
        b_lines = [ln.strip() for ln in b.strip().splitlines() if ln.strip()]
        if len(b_lines) < 2:
            continue
        m = None
        text_start_idx = 1
        for i, ln in enumerate(b_lines[:2]):
            m = time_re.search(ln)
            if m:
                text_start_idx = i + 1
                break
        if not m or text_start_idx >= len(b_lines):
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = [int(x) for x in m.groups()]
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        txt = normalize_romanian_diacritics(" ".join(b_lines[text_start_idx:]))
        if txt:
            cues.append({"start_sec": round(t0, 3), "end_sec": round(t1, 3), "text": txt})
    return cues


def _transcribe_via_mlx_whisper(wav_path, language, model_size, ro_prompt):
    """macOS Apple Silicon accelerated Whisper via mlx_whisper (Metal / Unified Memory)."""
    try:
        import mlx_whisper
        repo_map = {
            "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
            "large-v3": "mlx-community/whisper-large-v3-mlx",
            "medium": "mlx-community/whisper-medium-mlx",
            "small": "mlx-community/whisper-small-mlx",
            "base": "mlx-community/whisper-base-mlx",
        }
        hf_repo = repo_map.get(str(model_size), str(model_size))
        res = mlx_whisper.transcribe(
            wav_path,
            path_or_hf_repo=hf_repo,
            language=language if language != "auto" else None,
            initial_prompt=ro_prompt,
            word_timestamps=True,
        )
        segs = []
        for s in (res.get("segments") or []):
            w_list = [
                type("W", (), {"word": w.get("word", ""), "start": w.get("start", s.get("start", 0.0)), "end": w.get("end", s.get("end", 0.0))})()
                for w in (s.get("words") or [])
            ]
            segs.append(type("S", (), {"text": s.get("text", ""), "start": s.get("start", 0.0), "end": s.get("end", 0.0), "words": w_list})())
        return (segs, res.get("language") or language) if segs else None
    except Exception:
        return None


def _transcribe_via_lemonade_api(wav_path, language, model_size, ro_prompt):
    """Windows AMD Ryzen AI XDNA 2 NPU Whisper via local Lemonade Server OpenAI-compatible API."""
    from studio_platform import get_lemonade_url
    base_url = get_lemonade_url()
    if not base_url:
        return None
    try:
        import json as _json
        import urllib.request
        import uuid
        boundary = f"----VStudio{uuid.uuid4().hex}"
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()
        parts = []
        def _field(name, val):
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8"))
        _field("model", f"Whisper-{model_size}" if not str(model_size).lower().startswith("whisper") else str(model_size))
        if language and language != "auto":
            _field("language", language)
        if ro_prompt:
            _field("prompt", ro_prompt)
        _field("response_format", "verbose_json")
        _field("timestamp_granularities[]", "word")
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode("utf-8")
            + wav_bytes + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        req = urllib.request.Request(
            f"{base_url}/v1/audio/transcriptions",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = _json.loads(resp.read().decode("utf-8", errors="replace"))
        words_top = data.get("words") or []
        segs = []
        if data.get("segments"):
            for s in data["segments"]:
                w_list = [
                    type("W", (), {"word": w.get("word", ""), "start": w.get("start", s.get("start", 0.0)), "end": w.get("end", s.get("end", 0.0))})()
                    for w in (s.get("words") or [])
                ]
                segs.append(type("S", (), {"text": s.get("text", ""), "start": s.get("start", 0.0), "end": s.get("end", 0.0), "words": w_list})())
        elif words_top:
            w_list = [
                type("W", (), {"word": w.get("word", ""), "start": w.get("start", 0.0), "end": w.get("end", 0.0)})()
                for w in words_top
            ]
            segs.append(type("S", (), {"text": data.get("text", ""), "start": words_top[0].get("start", 0.0), "end": words_top[-1].get("end", 0.0), "words": w_list})())
        if not segs:
            return None
        return segs, data.get("language") or language
    except Exception:
        return None


def _get_whisper_model(model_size="large-v3-turbo"):
    global _WHISPER_MODELS
    if model_size not in _WHISPER_MODELS:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel
        _WHISPER_MODELS[model_size] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=min(os.cpu_count() or 8, 8),
            download_root=WHISPER_CACHE_DIR,
        )
    return _WHISPER_MODELS[model_size]


def _join_ro_words(word_objs):
    """Joins Whisper word tokens cleanly, fixing Romanian hyphenated contractions like 'N -am' -> 'N-am'."""
    import re
    txt = " ".join(x["word"] for x in word_objs)
    txt = re.sub(r"\s+-", "-", txt)
    txt = re.sub(r"-\s+", "-", txt)
    txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
    return txt.strip()


def detect_audio_silences(media_path, noise_db=-34.0, min_silence_sec=0.45):
    """Uses FFmpeg's fast native silencedetect filter to find dead-air / pause intervals in a video/audio file.
    Returns list of {'start_sec', 'end_sec', 'duration_sec'}."""
    import re
    if not media_path or not os.path.exists(media_path):
        return []
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-i", media_path,
        "-vn",
        "-af", f"silencedetect=noise={float(noise_db):.1f}dB:d={float(min_silence_sec):.2f}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    silences = []
    cur_start = None
    for line in (res.stderr or "").splitlines():
        m_s = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_s:
            cur_start = float(m_s.group(1))
            continue
        m_e = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if m_e:
            end_s = float(m_e.group(1))
            dur_s = float(m_e.group(2))
            start_s = cur_start if cur_start is not None else max(0.0, end_s - dur_s)
            silences.append({
                "start_sec": round(start_s, 2),
                "end_sec": round(end_s, 2),
                "duration_sec": round(dur_s, 2),
            })
            cur_start = None
    if cur_start is not None:
        try:
            meta_dur = float(inspect_media(media_path, detect_focus=False).get("duration_sec") or 0.0)
            if meta_dur > cur_start + float(min_silence_sec):
                silences.append({
                    "start_sec": round(cur_start, 2),
                    "end_sec": round(meta_dur, 2),
                    "duration_sec": round(meta_dur - cur_start, 2),
                })
        except Exception:
            pass
    return silences


def transcribe_media_ro(
    media_path,
    language="ro",
    model_size="large-v3-turbo",
    max_words_per_cue=4,
    max_chars_per_cue=28,
    start_offset_sec=0.0,
    clip_start_sec=0.0,
    clip_duration_sec=None,
    max_lines=None,
):
    """Transcribes Romanian (or any language) speech from a video/audio file using faster-whisper
    with word-level timestamps, and groups words into clean Instagram Reel subtitle cues."""
    if not os.path.exists(media_path):
        raise FileNotFoundError(f"Media file not found: {media_path}")

    # Extract 16kHz mono WAV slice via FFmpeg for exact trim alignment
    import tempfile
    ffmpeg_exe = get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        wav_path = tmp_wav.name

    try:
        cmd = [ffmpeg_exe, "-y"]
        if clip_start_sec > 0:
            cmd += ["-ss", f"{clip_start_sec:.3f}"]
        cmd += ["-i", media_path]
        if clip_duration_sec is not None and clip_duration_sec > 0:
            cmd += ["-t", f"{clip_duration_sec:.3f}"]
        cmd += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_path]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1024:
            return {"language": language, "cues": [], "full_text": "", "note": "No audio stream or silent clip"}

        # Read 16kHz mono PCM WAV directly into float32 array (bypasses PyAV version incompatibilities)
        import wave
        with wave.open(wav_path, "rb") as wf:
            raw_pcm = wf.readframes(wf.getnframes())
        audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio_np.size < 1600:
            return {"language": language, "cues": [], "full_text": "", "note": "Audio clip too short"}

        ro_prompt = "Transcriere exactă în limba română, cu diacritice corecte: ă, â, î, ș, ț." if language == "ro" else None
        segments = None
        info = None
        # 1. Try Windows AMD XDNA 2 NPU via local Lemonade Server (when configured)
        lem_res = _transcribe_via_lemonade_api(wav_path, language, model_size, ro_prompt)
        if lem_res is not None:
            segments, det_lang = lem_res
            info = type("Info", (), {"language": det_lang})()
        # 2. Try macOS Apple Silicon MLX Whisper (Metal / Unified Memory)
        if segments is None:
            from studio_platform import IS_MACOS
            if IS_MACOS:
                mlx_res = _transcribe_via_mlx_whisper(wav_path, language, model_size, ro_prompt)
                if mlx_res is not None:
                    segments, det_lang = mlx_res
                    info = type("Info", (), {"language": det_lang})()
        # 3. Universal local fallback: faster-whisper (INT8 CPU)
        if segments is None:
            model = _get_whisper_model(model_size=model_size)
            segments, info = model.transcribe(
                audio_np,
                language=language if language != "auto" else None,
                initial_prompt=ro_prompt,
                beam_size=3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350, "threshold": 0.35},
                word_timestamps=True,
            )

        cues = []
        full_parts = []
        for seg in segments:
            seg_text = normalize_romanian_diacritics(seg.text)
            if seg_text:
                full_parts.append(seg_text)

            words = getattr(seg, "words", None) or []
            if not words:
                if seg_text:
                    cues.append({
                        "start_sec": round(float(seg.start) + start_offset_sec, 3),
                        "end_sec": round(float(seg.end) + start_offset_sec, 3),
                        "text": seg_text,
                    })
                continue

            # Group words into clean Instagram Reels chunks (max_words_per_cue or max_chars_per_cue)
            buf_words = []
            buf_chars = 0
            for w_obj in words:
                w_txt = normalize_romanian_diacritics(w_obj.word)
                if not w_txt:
                    continue
                w_start = round(float(w_obj.start) + start_offset_sec, 3)
                w_end = round(float(w_obj.end) + start_offset_sec, 3)

                if buf_words and (
                    len(buf_words) >= max_words_per_cue
                    or (buf_chars + 1 + len(w_txt)) > max_chars_per_cue
                    or (w_start - buf_words[-1]["end_sec"]) > 0.65
                ):
                    cues.append({
                        "start_sec": buf_words[0]["start_sec"],
                        "end_sec": max(buf_words[-1]["end_sec"], round(buf_words[0]["start_sec"] + 0.65, 3)),
                        "text": _join_ro_words(buf_words),
                        "words": buf_words,
                    })
                    buf_words = []
                    buf_chars = 0

                buf_words.append({"word": w_txt, "start_sec": w_start, "end_sec": w_end})
                buf_chars += len(w_txt) + (1 if buf_chars > 0 else 0)

            if buf_words:
                cues.append({
                    "start_sec": buf_words[0]["start_sec"],
                    "end_sec": max(buf_words[-1]["end_sec"], round(buf_words[0]["start_sec"] + 0.65, 3)),
                    "text": _join_ro_words(buf_words),
                    "words": buf_words,
                })

        # Prevent 0.65s minimum cue floor from overlapping the next cue
        for i in range(len(cues) - 1):
            nxt_s = float(cues[i + 1]["start_sec"])
            if float(cues[i]["end_sec"]) > nxt_s - 0.02:
                cues[i]["end_sec"] = round(max(float(cues[i]["start_sec"]) + 0.05, nxt_s - 0.02), 3)

        if max_lines is not None:
            for c in cues:
                c["max_lines"] = int(max_lines)

        return {
            "path": os.path.abspath(media_path),
            "language": getattr(info, "language", language),
            "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
            "full_text": " ".join(full_parts),
            "cue_count": len(cues),
            "cues": cues,
        }
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass


def compact_cues_for_llm(cues):
    """Returns token-lean cue list (drops per-word timestamp arrays) for LLM stdout summaries."""
    out = []
    for c in (cues or []):
        out.append({
            "start_sec": c.get("start_sec", 0.0),
            "end_sec": c.get("end_sec", 0.0),
            "text": c.get("text", ""),
        })
    return out


def measure_audio_loudness_ebur128(media_path):
    """Measures integrated loudness (LUFS) and true peak (dBTP) via FFmpeg `ebur128=peak=true`.

    Returns {'integrated_lufs': float|None, 'true_peak_dbtp': float|None, 'audio_clipped': bool}.
    """
    import re

    cmd = [
        get_ffmpeg_exe(),
        "-hide_banner",
        "-nostats",
        "-i", os.path.abspath(media_path),
        "-vn",
        "-filter_complex", "ebur128=peak=true",
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    stderr = res.stderr or ""
    idx = stderr.rfind("Summary:")
    summary_txt = stderr[idx:] if idx >= 0 else stderr

    lufs = None
    m_i = re.search(r"Integrated loudness:\s*[\r\n]+\s*I:\s*([+-]?\d+(?:\.\d+)?)\s*LUFS", summary_txt)
    if m_i:
        lufs = round(float(m_i.group(1)), 2)

    true_peak = None
    m_tp = re.search(r"True peak:\s*[\r\n]+\s*Peak:\s*([+-]?\d+(?:\.\d+)?|-inf)\s*dBFS", summary_txt, re.IGNORECASE)
    if m_tp and m_tp.group(1).lower() != "-inf":
        true_peak = round(float(m_tp.group(1)), 2)

    clipped = bool(true_peak is not None and true_peak > -0.1)
    return {
        "integrated_lufs": lufs,
        "true_peak_dbtp": true_peak,
        "audio_clipped": clipped,
    }
