import os
import sys
import copy
import time
import json
import hashlib
import argparse
import tempfile
import subprocess
from collections import deque
import numpy as np
import cv2

# Ensure local imports work regardless of current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from studio_platform import (
    PLATFORM_NAME,
    DEFAULT_EXPORT_DIR,
    QC_SCRATCH_DIR,
    PREFERRED_HW_ENCODER,
    HW_ENCODER_LABEL,
    get_platform_summary,
    get_onnx_providers,
    resolve_font_path,
)
from media_ingest import (
    RESOLUTION_PRESETS,
    get_ffmpeg_exe,
    inspect_media,
    normalize_video_clip,
)
from transitions_and_fx import (
    MODEL_CACHE_DIR,
    BW_STYLES,
    PICTURE_LAYOUT_PRESETS,
    SUBTITLE_STYLES,
    PRO_TRANSITION_TYPES,
    render_transition_frames,
    apply_color_grade,
    apply_color_adjust,
    has_active_color_adjust,
    merge_color_adjust,
    apply_bw_blend,
    apply_clip_bw_fade,
    apply_color_fades,
    detect_face_center_norm,
    apply_zoom_moments,
    apply_eased_zoom_frame,
    build_speed_ramp_mapping,
    build_title_overlay_plate,
    composite_title_on_frame,
    expand_clip_subtitle_cues,
    composite_subtitle_on_frame,
    composite_pictures_on_frame,
    render_photo_clip_base_frame,
    apply_video_frame_motion,
)
from audio_engine import (
    VOICE_ENHANCE_MODES,
    ensure_rnnoise_model,
    build_voice_enhance_filter,
    build_timeline_master_audio,
    snap_clips_to_beats,
    detect_audio_silences,
    measure_audio_loudness_ebur128,
    transcribe_media_ro,
    compact_cues_for_llm,
    write_srt_file,
    parse_srt_file,
)
from optical_stabilizer import (
    HAS_SCIPY_LP,
    STABILIZE_MODES,
    parse_stabilize_config,
    stabilize_cache_tag,
    extract_camera_motion,
    compute_shake_metrics,
)
from video_masking import (
    MASK_PRESETS,
    MASK_TYPES,
    CompiledLayerMask,
    extract_ai_subject_matte_video,
)
from ai_workflow import (
    COLOR_QUICK_PRESETS,
    build_auto_draft_timeline,
    build_visual_clip_index,
    build_folder_visual_index,
    check_timeline,
    render_timeline_storyboard,
    edit_add_picture,
    edit_add_broll,
    edit_add_bw_fade,
    edit_add_question,
    edit_ripple_cut_range,
    edit_cut_phrase,
    edit_zoom_phrase,
    edit_broll_phrase,
    edit_hook_phrase,
    edit_reframe_settings,
    edit_clip_settings,
    edit_color_adjust,
    edit_audio_settings,
    edit_batch,
    build_studio_schema,
)
from motion_blur import (
    MOTION_BLUR_MODES,
    parse_motion_blur_config,
    motion_blur_cache_tag,
    apply_motion_blur_to_video,
)
from broll_engine import (
    BROLL_LAYOUTS,
    BRollOverlayManager,
    compute_broll_audio_segments,
)
from auto_reframe import (
    AUTO_REFRAME_MODES,
    ensure_yunet_model,
    parse_auto_reframe_config,
    reframe_cache_tag,
    reframe_and_normalize_clip,
)

NORM_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "norm_clips")
MATTE_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "matte_cache")
REFRAME_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "reframe_cache")
os.makedirs(NORM_CACHE_DIR, exist_ok=True)
os.makedirs(MATTE_CACHE_DIR, exist_ok=True)
PRESETS_JSON_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "references", "presets.json"))
X264_PRESET_NAMES = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"}


def compute_norm_cache_path(
    path,
    mtime,
    start_sec,
    duration_sec,
    norm_speed,
    target_w,
    target_h,
    norm_fps,
    fit_mode,
    focus_xy,
    ffmpeg_crop_scale=1.0,
    stabilize=None,
    motion_blur=None,
    auto_reframe=None,
    quality_tier="hq",
):
    """Canonical cache path generator shared by prepare_clip_stream and _estimate_clip_info."""
    dur_val = float(duration_sec) if duration_sec is not None else None
    stab_tag = stabilize_cache_tag(stabilize)
    stab_suffix = f"_{stab_tag}" if stab_tag != "nostab" else ""
    mb_tag = motion_blur_cache_tag(motion_blur)
    mb_suffix = f"_{mb_tag}" if mb_tag != "nomb" else ""
    rf_tag = reframe_cache_tag(auto_reframe)
    rf_suffix = f"_{rf_tag}" if rf_tag != "noreframe" else ""
    qt_suffix = f"_{quality_tier}" if quality_tier and quality_tier != "hq" else ""
    key = (
        f"{os.path.abspath(path)}_{int(mtime)}_{float(start_sec)}_{dur_val}_"
        f"{float(norm_speed)}_{int(target_w)}x{int(target_h)}_{int(norm_fps)}_"
        f"{fit_mode}_{focus_xy}_{float(ffmpeg_crop_scale):.3f}{stab_suffix}{mb_suffix}{rf_suffix}{qt_suffix}_v5_vidonly"
    )
    norm_name = hashlib.md5(key.encode("utf-8")).hexdigest()[:14]
    return os.path.join(NORM_CACHE_DIR, f"norm_{norm_name}.mp4")


def _prune_cache_dir(cache_dir, max_bytes, max_age_days, remove_all=False):
    if not os.path.isdir(cache_dir):
        return {"removed_files": 0, "freed_bytes": 0, "remaining_files": 0, "remaining_bytes": 0}
    now = time.time()
    cutoff = now - float(max_age_days) * 86400.0
    entries = []
    for de in os.scandir(cache_dir):
        if not de.is_file():
            continue
        try:
            st = de.stat()
            entries.append((de.path, st.st_size, max(st.st_mtime, st.st_atime)))
        except OSError:
            pass

    removed = 0
    freed = 0
    kept = []
    for fpath, sz, ts in entries:
        if remove_all or ts < cutoff:
            try:
                os.remove(fpath)
                removed += 1
                freed += sz
            except OSError:
                kept.append((fpath, sz, ts))
        else:
            kept.append((fpath, sz, ts))

    kept.sort(key=lambda x: x[2])
    total_sz = sum(x[1] for x in kept)
    final_kept = []
    for fpath, sz, ts in kept:
        if total_sz > max_bytes:
            try:
                os.remove(fpath)
                removed += 1
                freed += sz
                total_sz -= sz
            except OSError:
                final_kept.append((fpath, sz, ts))
        else:
            final_kept.append((fpath, sz, ts))

    return {
        "removed_files": removed,
        "freed_bytes": freed,
        "remaining_files": len(final_kept),
        "remaining_bytes": sum(x[1] for x in final_kept),
    }


def prune_norm_cache(max_bytes=2 * 1024 * 1024 * 1024, max_age_days=14, remove_all=False, include_aux_caches=True):
    """Evicts old or excess files from models/norm_clips (and matte_cache/reframe_cache) using LRU policy."""
    r_norm = _prune_cache_dir(NORM_CACHE_DIR, max_bytes=max_bytes, max_age_days=max_age_days, remove_all=remove_all)
    total_removed = r_norm["removed_files"]
    total_freed = r_norm["freed_bytes"]
    total_rem_files = r_norm["remaining_files"]
    total_rem_bytes = r_norm["remaining_bytes"]
    if include_aux_caches:
        for aux_dir, aux_cap in (
            (MATTE_CACHE_DIR, max(max_bytes // 2, 512 * 1024 * 1024)),
            (REFRAME_CACHE_DIR, 256 * 1024 * 1024),
        ):
            r_aux = _prune_cache_dir(aux_dir, max_bytes=aux_cap, max_age_days=max_age_days, remove_all=remove_all)
            total_removed += r_aux["removed_files"]
            total_freed += r_aux["freed_bytes"]
            total_rem_files += r_aux["remaining_files"]
            total_rem_bytes += r_aux["remaining_bytes"]
    return {
        "removed_files": total_removed,
        "freed_mb": round(total_freed / (1024.0 * 1024.0), 1),
        "remaining_files": total_rem_files,
        "remaining_mb": round(total_rem_bytes / (1024.0 * 1024.0), 1),
    }


def cmd_clean_cache(args):
    """Prunes old/excess normalized video cache files in models/norm_clips."""
    max_mb = float(getattr(args, "max_mb", 2048.0))
    max_days = float(getattr(args, "max_days", 14.0))
    remove_all = bool(getattr(args, "all", False))
    res = prune_norm_cache(
        max_bytes=int(max_mb * 1024 * 1024),
        max_age_days=max_days,
        remove_all=remove_all,
    )
    res["status"] = "ok"
    res["cache_dir"] = NORM_CACHE_DIR
    print(json.dumps(res, indent=2))


def load_studio_presets():
    """Loads named timeline presets from references/presets.json, resolving `extends` inheritance."""
    if not os.path.exists(PRESETS_JSON_PATH):
        return {}
    try:
        with open(PRESETS_JSON_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}

    resolved = {}

    def _resolve(name, seen):
        if name in resolved:
            return resolved[name]
        cfg = raw.get(name)
        if not isinstance(cfg, dict):
            return {}
        parent_name = str(cfg.get("extends") or "").strip()
        if parent_name and parent_name in raw and parent_name not in seen:
            base = copy.deepcopy(_resolve(parent_name, seen | {name}))
        else:
            base = {}
        replace_ca = bool(cfg.get("replace_color_adjust", False))
        for k, v in cfg.items():
            if k in ("extends", "replace_color_adjust"):
                continue
            if k == "color_adjust" and not replace_ca and isinstance(v, dict) and isinstance(base.get("color_adjust"), dict):
                merged_ca = copy.deepcopy(base["color_adjust"])
                merged_ca.update(v)
                base["color_adjust"] = merged_ca
            elif k == "question_defaults" and isinstance(v, dict) and isinstance(base.get("question_defaults"), dict):
                merged_qd = copy.deepcopy(base["question_defaults"])
                merged_qd.update(v)
                base["question_defaults"] = merged_qd
            else:
                base[k] = copy.deepcopy(v)
        resolved[name] = base
        return base

    for k in raw:
        if not str(k).startswith("_"):
            _resolve(k, {k})
    return resolved


def resolve_timeline_presets_and_questions(raw_tl):
    """Applies named `preset` inheritance and expands high-level `questions[]` into
    `subtitles[]`, `audio_mutes[]`, and `sfx_events[]` on a shallow copy of the timeline."""
    tl = dict(raw_tl or {})
    presets = load_studio_presets()

    # 1. Apply named studio preset if `preset` (or `studio_preset`) matches a key in presets.json
    raw_preset = str(tl.get("studio_preset") or tl.get("preset") or "").strip()
    preset_name = raw_preset if raw_preset in presets else None
    q_defaults = {
        "font": "georgia",
        "size": 84,
        "color": "#FFFFFF",
        "y_pct": 20,
        "animation": "typewriter_drop",
        "mute_voice": True,
        "mute_fade_sec": 0.08,
        "sfx": True,
        "sfx_type": "mechanical_keyboard",
        "sfx_volume": 0.72,
    }
    if preset_name and preset_name in presets:
        p_cfg = presets[preset_name]
        if isinstance(p_cfg.get("question_defaults"), dict):
            q_defaults.update(p_cfg["question_defaults"])
        if isinstance(tl.get("question_defaults"), dict):
            q_defaults.update(tl["question_defaults"])
        merged = {}
        for k, v in p_cfg.items():
            if k in ("description", "question_defaults"):
                continue
            merged[k] = copy.deepcopy(v)
        for k, v in tl.items():
            if k == "color_adjust" and isinstance(v, dict) and isinstance(merged.get("color_adjust"), dict):
                if len(v) == 0:
                    merged["color_adjust"] = {}
                else:
                    ca = copy.deepcopy(merged["color_adjust"])
                    ca.update(v)
                    merged["color_adjust"] = ca
            else:
                merged[k] = v
        tl = merged
        tl["_resolved_preset"] = preset_name
    else:
        if isinstance(tl.get("question_defaults"), dict):
            q_defaults.update(tl["question_defaults"])
        if raw_preset and raw_preset.lower() != "none" and raw_preset.lower() not in X264_PRESET_NAMES:
            tl["_unknown_preset"] = raw_preset

    # 2. Expand high-level `questions[]` into typewriter header cues + voice mutes + keyboard SFX
    questions = tl.get("questions")
    if isinstance(questions, list) and len(questions) > 0:
        subs = list(tl.get("subtitles") or [])
        mutes = list(tl.get("audio_mutes") or [])
        sfx_evs = list(tl.get("sfx_events") or [])
        # Stagger keyboard recording offsets so consecutive questions sound distinct
        kb_offsets = [0.04, 2.38, 4.72, 7.05, 1.18]

        for q_idx, q in enumerate(questions):
            if not isinstance(q, dict) or not q.get("text"):
                continue
            q_text = str(q["text"]).strip()
            q_start = max(0.0, float(q.get("start_sec", 0.0)))
            q_end = max(q_start + 0.5, float(q.get("end_sec", q_start + 2.2)))
            q_dur = q_end - q_start

            # Auto-compute natural typing duration proportional to character count
            auto_type_dur = round(float(np.clip(len(q_text) * 0.052, 0.75, min(q_dur * 0.75, 2.0))), 2)
            type_dur = float(q.get("type_duration_sec", auto_type_dur))

            cue = {
                "start_sec": round(q_start, 3),
                "end_sec": round(q_end, 3),
                "text": q_text,
                "font": q.get("font", q_defaults["font"]),
                "size": int(q.get("size", q_defaults["size"])),
                "color": q.get("color", q_defaults["color"]),
                "y_pct": float(q.get("y_pct", q_defaults["y_pct"])),
                "animation": q.get("animation", q_defaults["animation"]),
                "type_duration_sec": type_dur,
                "max_lines": int(q.get("max_lines", 3)),
            }
            subs.append(cue)

            if bool(q.get("mute_voice", q_defaults["mute_voice"])):
                m_start = float(q.get("mute_start_sec", q_start))
                m_end = float(q.get("mute_end_sec", q_end))
                m_fade = float(q.get("mute_fade_sec", q_defaults["mute_fade_sec"]))
                mutes.append({
                    "start_sec": round(max(0.0, m_start), 3),
                    "end_sec": round(max(m_start + 0.1, m_end), 3),
                    "fade_sec": m_fade,
                })

            if bool(q.get("sfx", q_defaults["sfx"])):
                s_start = float(q.get("sfx_start_sec", max(0.0, q_start - 0.07)))
                s_dur = float(q.get("sfx_duration_sec", min(q_dur, type_dur + 0.08)))
                s_off = float(q.get("sfx_offset_sec", kb_offsets[q_idx % len(kb_offsets)]))
                sfx_evs.append({
                    "type": q.get("sfx_type", q_defaults["sfx_type"]),
                    "start_sec": round(max(0.0, s_start), 3),
                    "duration_sec": round(max(0.3, s_dur), 3),
                    "source_offset_sec": s_off,
                    "volume": float(q.get("sfx_volume", q_defaults["sfx_volume"])),
                    "chars": len(q_text),
                })

        subs.sort(key=lambda c: float(c.get("start_sec", 0.0)))
        tl["subtitles"] = subs
        tl["audio_mutes"] = mutes
        tl["sfx_events"] = sfx_evs

    return tl


def resolve_resolution(res_spec, first_media_meta=None):
    """Resolves a resolution preset string ('9:16', '16:9', '4k', 'source', or 'WxH') to (width, height)."""
    if not res_spec or str(res_spec).lower() == "source":
        if first_media_meta:
            w = int(first_media_meta.get("width", 1920))
            h = int(first_media_meta.get("height", 1080))
            return (w // 2) * 2, (h // 2) * 2
        return (1080, 1920)

    key = str(res_spec).lower().strip()
    if key in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[key]

    if "x" in key:
        parts = key.split("x")
        w, h = int(parts[0]), int(parts[1])
        return (w // 2) * 2, (h // 2) * 2

    raise ValueError(f"Unknown resolution preset '{res_spec}'. Valid presets: {list(RESOLUTION_PRESETS.keys())} or 'source' or 'WxH'.")


def resolve_fps(fps_spec, first_media_meta=None):
    """Resolves FPS ('24', '30', '60', 'source') to integer/float FPS."""
    if not fps_spec or str(fps_spec).lower() == "source":
        if first_media_meta and first_media_meta.get("fps"):
            return int(round(float(first_media_meta["fps"])))
        return 30
    return int(round(float(fps_spec)))


def cmd_doctor(args):
    """Runs hardware & dependency diagnostics for the local video editing pipeline."""
    ffmpeg_exe = get_ffmpeg_exe()
    hw_enc = resolve_video_encoder(PREFERRED_HW_ENCODER)
    kb_wav = os.path.join(MODEL_CACHE_DIR, "sfx", "mechanical_keyboard_real.wav")
    presets = load_studio_presets()

    try:
        import rembg as _rembg_chk  # noqa: F401
        has_rembg = True
    except Exception:
        has_rembg = False

    report = {
        "status": "ok",
        "platform": get_platform_summary(),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "opencl_gpu_enabled": bool(cv2.ocl.useOpenCL()),
        "ffmpeg_executable": ffmpeg_exe,
        "ffmpeg_exists": os.path.exists(ffmpeg_exe),
        "hw_preview_encoder": hw_enc,
        "hw_preview_ready": (hw_enc == PREFERRED_HW_ENCODER and PREFERRED_HW_ENCODER != "libx264"),
        "amf_gpu_preview_ready": (hw_enc == "h264_amf"),
        "videotoolbox_preview_ready": (hw_enc == "h264_videotoolbox"),
        "default_export_dir": DEFAULT_EXPORT_DIR,
        "default_export_dir_exists": os.path.isdir(DEFAULT_EXPORT_DIR),
        "presets_loaded": list(presets.keys()),
        "keyboard_sfx_ready": os.path.exists(kb_wav),
        "fonts_resolved": {k: resolve_font_path(k) for k in ("segoe", "georgia", "bahnschrift", "arial")},
        "pro_transitions": PRO_TRANSITION_TYPES,
        "subtitle_styles": SUBTITLE_STYLES,
        "optical_stabilizer_ready": True,
        "optical_stabilizer_solver": "scipy_highs_l1" if HAS_SCIPY_LP else "gaussian_fallback",
        "stabilize_modes": sorted(STABILIZE_MODES.keys()),
        "video_masking_ready": True,
        "ai_subject_matting_ready": has_rembg,
        "mask_presets": sorted(MASK_PRESETS.keys()),
        "mask_types": list(MASK_TYPES),
        "motion_blur_ready": True,
        "motion_blur_modes": sorted(MOTION_BLUR_MODES.keys()),
        "neural_voice_isolation_ready": bool(ensure_rnnoise_model(allow_download=False)),
        "voice_enhance_modes": list(VOICE_ENHANCE_MODES),
        "auto_reframe_ready": True,
        "auto_reframe_yunet_cached": bool(ensure_yunet_model(allow_download=False)),
        "auto_reframe_modes": sorted(AUTO_REFRAME_MODES.keys()),
        "romanian_whisper_ready": True,
    }
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def cmd_inspect(args):
    """Inspects one or more video files via FFmpeg."""
    results = []
    for p in args.inputs:
        results.append(inspect_media(p, detect_focus=False))

    payload = {"count": len(results), "media": results}
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


def cmd_analyze(args):
    """All-in-one local media analyzer for Sony clips or shoot folders:
    - Single clip: runs inspect + FFmpeg silencedetect + optional Romanian Whisper + optional --visual contact sheet.
    - Folder path: scans all video clips locally and builds one combined visual index sheet + compact clip table."""
    in_path = os.path.abspath(args.input)

    # Folder / multi-clip visual index mode
    if os.path.isdir(in_path):
        folder_name = os.path.basename(in_path.rstrip("\\/")) or "folder"
        sheet_out = getattr(args, "visual_out", None) or os.path.join(QC_SCRATCH_DIR, f"{folder_name}_folder_index.jpg")
        full_folder = build_folder_visual_index(in_path, sheet_out, max_clips=int(getattr(args, "max_clips", 32) or 32))
        if getattr(args, "output", None):
            out_abs = os.path.abspath(args.output)
            os.makedirs(os.path.dirname(out_abs), exist_ok=True)
            with open(out_abs, "w", encoding="utf-8") as f:
                json.dump(full_folder, f, indent=2, ensure_ascii=False)
        compact_folder = {
            "status": "ok",
            "mode": "folder_visual_index",
            "folder": full_folder["folder"],
            "saved_json": os.path.abspath(args.output).replace("\\", "/") if getattr(args, "output", None) else None,
            "clip_count": full_folder["clip_count"],
            "contact_sheet_path": full_folder["contact_sheet_path"],
            "clips_summary": full_folder["clips_summary"],
        }
        print(json.dumps(compact_folder, indent=2, ensure_ascii=False))
        return

    meta = inspect_media(in_path, detect_focus=False)
    has_audio = bool(meta.get("has_audio", False))

    silences = []
    if has_audio and meta.get("media_type") == "video":
        silences = detect_audio_silences(
            in_path,
            noise_db=float(getattr(args, "silence_db", -34.0)),
            min_silence_sec=float(getattr(args, "min_silence", 0.85)),
        )

    tr_full = None
    if has_audio and not getattr(args, "no_transcribe", False):
        tr_full = transcribe_media_ro(
            in_path,
            language=getattr(args, "language", "ro") or "ro",
            model_size=getattr(args, "model", "large-v3-turbo") or "large-v3-turbo",
            max_words_per_cue=int(getattr(args, "max_words", 4)),
            max_chars_per_cue=int(getattr(args, "max_chars", 28)),
            max_lines=int(getattr(args, "max_lines", 1)),
        )
        # Release Whisper RAM (~1.5-2.2 GB) before decoding 4K frames for --visual
        try:
            from audio_engine import unload_whisper_models
            unload_whisper_models()
        except Exception:
            pass

    audio_effectively_silent = False
    if not has_audio:
        audio_effectively_silent = True
    elif silences and meta.get("duration_sec", 0.0) > 0.5:
        total_sil = sum(float(s.get("duration_sec", 0.0)) for s in silences)
        if total_sil >= float(meta["duration_sec"]) * 0.96 and not (tr_full and tr_full.get("cues")):
            audio_effectively_silent = True

    visual_info = None
    if getattr(args, "visual", False) and meta.get("media_type") == "video":
        stem = os.path.splitext(os.path.basename(in_path))[0] or "clip"
        sheet_out = getattr(args, "visual_out", None) or os.path.join(QC_SCRATCH_DIR, f"{stem}_visual_index.jpg")
        visual_info = build_visual_clip_index(
            in_path,
            sheet_out,
            num_samples=int(getattr(args, "samples", 12) or 12),
            fps_hint=meta.get("fps", 25.0),
            has_audio=has_audio,
        )

    full_payload = {
        "status": "ok",
        "media": {
            "path": meta.get("path"),
            "filename": meta.get("filename"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "orientation": meta.get("orientation"),
            "fps": meta.get("fps"),
            "duration_sec": meta.get("duration_sec"),
            "has_audio": has_audio,
            "audio_effectively_silent": audio_effectively_silent,
            "is_hdr": meta.get("is_hdr", False),
            "auto_focus_xy": visual_info["recommended_focus_xy"] if visual_info else meta.get("auto_focus_xy"),
        },
        "silences": silences,
        "cue_count": len(tr_full.get("cues", [])) if tr_full else 0,
        "full_text": tr_full.get("full_text", "") if tr_full else "",
        "cues": tr_full.get("cues", []) if tr_full else [],
    }
    if visual_info is not None:
        full_payload["visual"] = visual_info

    if getattr(args, "output", None):
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(full_payload, f, indent=2, ensure_ascii=False)

    if getattr(args, "srt", None) and tr_full and tr_full.get("cues"):
        write_srt_file(tr_full["cues"], args.srt)

    # Print token-lean summary to stdout (omits raw_video_stream and per-word arrays)
    compact_silences = [f"{s['start_sec']:.2f}-{s['end_sec']:.2f} ({s['duration_sec']:.1f}s)" for s in silences]
    compact_cues = [f"[{c['start_sec']:.2f}-{c['end_sec']:.2f}] {c['text']}" for c in compact_cues_for_llm(full_payload["cues"])]
    compact_out = {
        "status": "ok",
        "saved_json": os.path.abspath(args.output) if getattr(args, "output", None) else None,
        "media": full_payload["media"],
        "silences": compact_silences,
        "cue_count": full_payload["cue_count"],
        "cues": compact_cues,
    }
    if visual_info is not None:
        compact_out["visual"] = visual_info
    print(json.dumps(compact_out, indent=2, ensure_ascii=False))


def cmd_draft(args):
    """Builds a minimal, ready-to-render rough-cut Timeline JSON locally from a video clip
    or existing `analyze` JSON: auto-cuts dead air, alternates lossless 4K crop scales,
    flags/drops retakes, and ripple-remaps all subtitle timestamps."""
    analysis_path = getattr(args, "analysis", None)
    in_path = getattr(args, "input", None)
    if not analysis_path and not in_path:
        raise ValueError("Provide either --input <video> or --analysis <analysis.json>.")

    silences = []
    cues = []
    focus_xy = None

    if analysis_path:
        with open(analysis_path, "r", encoding="utf-8-sig") as f:
            an = json.load(f)
        media = an.get("media") or {}
        src_path = os.path.abspath(in_path or media.get("path") or "")
        if not src_path:
            raise ValueError("Analysis JSON missing media.path; also pass --input <video>.")
        dur_sec = float(media.get("duration_sec") or 0.0)
        if dur_sec <= 0.0 and os.path.exists(src_path):
            dur_sec = float(inspect_media(src_path, detect_focus=False).get("duration_sec") or 0.0)
        silences = an.get("silences") or []
        cues = an.get("cues") or []
        focus_xy = media.get("auto_focus_xy")
    else:
        src_path = os.path.abspath(in_path)
        meta = inspect_media(src_path, detect_focus=False)
        dur_sec = float(meta.get("duration_sec") or 0.0)
        has_audio = bool(meta.get("has_audio", False))
        focus_xy = meta.get("auto_focus_xy")
        if has_audio and meta.get("media_type") == "video":
            silences = detect_audio_silences(
                src_path,
                noise_db=float(getattr(args, "silence_db", -34.0)),
                min_silence_sec=float(getattr(args, "min_pause", 0.90)) * 0.8,
            )
            if not getattr(args, "no_transcribe", False):
                tr = transcribe_media_ro(
                    src_path,
                    language=getattr(args, "language", "ro") or "ro",
                    model_size=getattr(args, "model", "large-v3-turbo") or "large-v3-turbo",
                    max_words_per_cue=int(getattr(args, "max_words", 4)),
                    max_chars_per_cue=int(getattr(args, "max_chars", 28)),
                    max_lines=int(getattr(args, "max_lines", 1)),
                )
                cues = tr.get("cues", [])

    crop_cycle_str = getattr(args, "crop_cycle", "1.0,1.16,1.28,1.16") or "1.0,1.16,1.28,1.16"
    crop_cycle = [float(x.strip()) for x in crop_cycle_str.split(",") if x.strip()]

    timeline, summary = build_auto_draft_timeline(
        source_path=src_path,
        duration_sec=dur_sec,
        silences=silences,
        cues=cues,
        preset=getattr(args, "preset", "alexandra_golden_slate"),
        auto_cut=not bool(getattr(args, "no_auto_cut", False)),
        alternate_crops=not bool(getattr(args, "no_alternate_crops", False)),
        crop_cycle=crop_cycle,
        focus_xy=focus_xy,
        min_pause_sec=float(getattr(args, "min_pause", 0.90)),
        pad_sec=float(getattr(args, "pad", 0.18)),
        exclude_ranges=getattr(args, "cut_ranges", None),
        detect_retakes=True,
        drop_retakes=bool(getattr(args, "drop_retakes", False)),
        detect_bloopers=True,
        drop_bloopers=bool(getattr(args, "drop_bloopers", False)),
    )

    out_path = getattr(args, "output", None)
    if not out_path:
        stem = os.path.splitext(os.path.basename(src_path))[0] or "draft"
        out_path = os.path.join("projects", f"{stem}_draft.json")
    out_abs = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    summary["output_timeline"] = out_abs.replace("\\", "/")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_check(args):
    """Zero-cost pre-flight timeline linter & text storyboard (<50ms, zero video decode)."""
    tl_path = os.path.abspath(args.timeline)
    with open(tl_path, "r", encoding="utf-8-sig") as f:
        raw_tl = json.load(f)
    strict = bool(getattr(args, "strict", False))
    report = check_timeline(raw_tl, resolve_fn=resolve_timeline_presets_and_questions, strict=strict)
    report["timeline_path"] = tl_path.replace("\\", "/")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if strict and not report.get("passed"):
        sys.exit(2)


def cmd_storyboard(args):
    """Renders 8-12 WYSIWYG proxy keyframes directly from a Timeline JSON in ~1-2s (no MP4 encode)."""
    tl_path = os.path.abspath(args.timeline)
    with open(tl_path, "r", encoding="utf-8-sig") as f:
        raw_tl = json.load(f)
    stem = os.path.splitext(os.path.basename(tl_path))[0] or "timeline"
    out_jpg = getattr(args, "output", None) or os.path.join(QC_SCRATCH_DIR, f"{stem}_storyboard.jpg")
    res = render_timeline_storyboard(
        raw_tl,
        out_jpg,
        num_frames=int(getattr(args, "frames", 8) or 8),
        resolve_fn=resolve_timeline_presets_and_questions,
        resolve_res_fn=resolve_resolution,
    )
    res["timeline_path"] = tl_path.replace("\\", "/")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_schema(args):
    """Prints a single ~350-token self-describing studio cheat sheet for any LLM."""
    presets = load_studio_presets()
    as_text = bool(getattr(args, "text", False))
    out = build_studio_schema(presets_dict=presets, as_text=as_text)
    if as_text:
        print(out)
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_edit(args):
    """Applies a single atomic edit to a Timeline JSON without rewriting it manually."""
    tl_path = os.path.abspath(args.timeline)
    with open(tl_path, "r", encoding="utf-8-sig") as f:
        tl = json.load(f)

    action = args.edit_action
    if action == "add-picture":
        res = edit_add_picture(
            tl,
            path=args.path,
            start_sec=args.start,
            end_sec=args.end,
            layout=args.layout,
            x_pct=args.x_pct,
            y_pct=args.y_pct,
            width_pct=args.width_pct,
            max_height_pct=args.max_height_pct,
            caption=args.caption,
            animation=args.animation,
            frame_style=args.frame_style,
            tilt_deg=args.tilt,
            dim_background=args.dim_background,
            ken_burns=args.ken_burns,
            z_order=args.z_order,
        )
    elif action == "add-broll":
        res = edit_add_broll(
            tl,
            path=args.path,
            start_sec=args.start,
            end_sec=args.end,
            source_start_sec=args.source_start,
            speed=args.speed,
            layout=args.layout,
            fit_mode=args.fit_mode,
            fade_in_sec=args.fade_in,
            fade_out_sec=args.fade_out,
            volume=args.volume,
            z_order=args.z_order,
        )
    elif action == "add-bw-fade":
        res = edit_add_bw_fade(
            tl,
            start_sec=args.start,
            end_sec=args.end,
            mode=args.mode,
            bw_style=args.style,
            fade_in_sec=args.fade_in,
            fade_out_sec=args.fade_out,
            intensity=args.intensity,
            contrast=args.contrast,
            vignette=args.vignette,
            hold_after=(True if args.hold_after else (False if args.no_hold_after else None)),
            after_subtitles=bool(args.after_subtitles),
            intro_sec=args.intro,
            outro_sec=args.outro,
        )
    elif action == "add-question":
        res = edit_add_question(
            tl,
            start_sec=args.start,
            end_sec=args.end,
            text=args.text,
            y_pct=args.y_pct,
            font=args.font,
            size=args.size,
        )
    elif action == "cut-range":
        res = edit_ripple_cut_range(tl, args.start, args.end, inspect_fn=inspect_media)
    elif action == "cut-phrase":
        res = edit_cut_phrase(tl, args.phrase, pad_sec=args.pad, inspect_fn=inspect_media)
    elif action == "zoom-phrase":
        res = edit_zoom_phrase(tl, args.phrase, scale=args.scale, mode=args.mode)
    elif action == "broll-phrase":
        res = edit_broll_phrase(
            tl,
            phrase=args.phrase,
            path=args.path,
            layout=args.layout,
            source_start_sec=args.source_start,
            speed=args.speed,
            volume=args.volume,
            fade_in_sec=args.fade_in,
            fade_out_sec=args.fade_out,
        )
    elif action == "hook-phrase":
        res = edit_hook_phrase(tl, args.phrase, pad_sec=args.pad, transition=args.transition, inspect_fn=inspect_media)
    elif action == "color":
        res = edit_color_adjust(
            tl,
            set_pairs=args.set,
            quick_preset=args.quick_preset,
            clip_index=args.clip,
            reset=bool(args.reset),
        )
    elif action == "reframe":
        res = edit_reframe_settings(
            tl,
            mode=args.mode,
            clip_index=args.clip,
            sample_stride=args.stride,
        )
    elif action == "clip":
        res = edit_clip_settings(
            tl,
            clip_index=args.index,
            j_cut_sec=args.j_cut,
            l_cut_sec=args.l_cut,
            crop_scale=args.crop_scale,
            transition=args.transition,
            transition_dur=args.transition_dur,
            speed=args.speed,
        )
    elif action == "audio":
        res = edit_audio_settings(
            tl,
            voice_enhance=args.voice,
            loudnorm=args.loudnorm,
            music_path=args.music,
            music_volume=args.music_volume,
            duck=args.duck,
        )
    elif action == "batch":
        ops_spec = str(args.ops or "").strip()
        if ops_spec == "-":
            raw_ops = sys.stdin.read()
        elif os.path.isfile(ops_spec):
            with open(ops_spec, "r", encoding="utf-8-sig") as f:
                raw_ops = f.read()
        else:
            raw_ops = ops_spec
        ops = json.loads(raw_ops)
        res = edit_batch(tl, ops, inspect_fn=inspect_media)
    else:
        raise ValueError(f"Unknown edit action: {action}")

    # Atomic write so a failed edit or interrupted process never corrupts the timeline file
    tl_dir = os.path.dirname(tl_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tl_edit_", suffix=".tmp", dir=tl_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(tl, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, tl_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    res["timeline_path"] = tl_path.replace("\\", "/")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_transcribe(args):
    """Transcribes Romanian (or specified language) speech from a video file or a Timeline JSON project
    using faster-whisper (INT8) with word-level timestamps, generating Instagram Reel cues and .srt files."""
    in_path = os.path.abspath(args.input)
    lang = getattr(args, "language", "ro") or "ro"
    model_size = getattr(args, "model", "large-v3-turbo") or "large-v3-turbo"
    style = getattr(args, "style", "clean_minimal") or "clean_minimal"
    max_words = int(getattr(args, "max_words", 4))
    max_chars = int(getattr(args, "max_chars", 28))
    max_lines = getattr(args, "max_lines", 1)
    include_full = bool(getattr(args, "full", False))

    if in_path.lower().endswith(".json"):
        with open(in_path, "r", encoding="utf-8-sig") as f:
            tl = json.load(f)
        resolved_tl = resolve_timeline_presets_and_questions(tl)
        clips = tl.get("clips", [])
        if not clips:
            raise ValueError("Timeline JSON contains no clips.")
        all_cues = []
        cursor_sec = 0.0
        prev_overlap_sec = 0.0

        for idx, clip_cfg in enumerate(clips):
            c_path = clip_cfg["path"]
            meta = inspect_media(c_path, detect_focus=False)
            next_trans = clip_cfg.get("transition_to_next")
            if isinstance(next_trans, str):
                next_trans = {"type": next_trans}
            elif not isinstance(next_trans, dict):
                next_trans = {}
            raw_t_type = str(next_trans.get("type", "none") or "none").strip().lower()
            if raw_t_type in ("none", "cut", "hard_cut", "") or idx >= len(clips) - 1:
                trans_out_sec = 0.0
            else:
                def_d = 0.60 if raw_t_type == "dip_to_black" else (0.65 if raw_t_type in ("bw_fade", "bw_dissolve") else (0.30 if raw_t_type.startswith("whip_pan") else 0.50))
                trans_out_sec = max(0.0, float(next_trans.get("duration_sec", def_d)))

            if meta["media_type"] == "photo":
                c_dur = float(clip_cfg.get("duration_sec", 2.5))
            else:
                start_s = float(clip_cfg.get("start_sec", 0.0))
                raw_dur = clip_cfg.get("duration_sec", None)
                src_dur = float(raw_dur) if raw_dur is not None else max(float(meta.get("duration_sec", 3.0)) - start_s, 0.5)
                speed = float(clip_cfg.get("speed", 1.0))
                c_dur = src_dur / max(speed, 0.1)

                if meta.get("has_audio") and not clip_cfg.get("mute", False) and abs(speed - 1.0) < 0.05:
                    tr_res = transcribe_media_ro(
                        c_path,
                        language=lang,
                        model_size=model_size,
                        max_words_per_cue=max_words,
                        max_chars_per_cue=max_chars,
                        start_offset_sec=max(0.0, cursor_sec - prev_overlap_sec),
                        clip_start_sec=start_s,
                        clip_duration_sec=src_dur,
                        max_lines=max_lines,
                    )
                    for cue in tr_res.get("cues", []):
                        cue["style"] = style
                        all_cues.append(cue)

            if trans_out_sec > 0.0:
                trans_out_sec = min(trans_out_sec, max(c_dur * 0.45, 0.1), max(c_dur - prev_overlap_sec - 0.1, 0.0))
            cursor_sec = max(0.0, cursor_sec - prev_overlap_sec) + c_dur
            prev_overlap_sec = trans_out_sec

        try:
            from audio_engine import unload_whisper_models
            unload_whisper_models()
        except Exception:
            pass

        tl["subtitle_style"] = style
        tl["subtitles"] = all_cues
        out_json = os.path.abspath(args.output or in_path)
        tl_dir = os.path.dirname(out_json) or "."
        fd, tmp_p = tempfile.mkstemp(prefix=".tl_tr_", suffix=".tmp", dir=tl_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(tl, f, indent=2, ensure_ascii=False)
            os.replace(tmp_p, out_json)
        except Exception:
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
            raise

        srt_path = getattr(args, "srt", None) or (os.path.splitext(out_json)[0] + f".{lang}.srt")
        write_srt_file(all_cues, srt_path)
        payload = {
            "status": "ok",
            "mode": "timeline_json",
            "timeline_path": os.path.abspath(out_json),
            "srt_path": os.path.abspath(srt_path),
            "language": lang,
            "subtitle_style": style,
            "cue_count": len(all_cues),
            "subtitles": all_cues if include_full else compact_cues_for_llm(all_cues),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    # Single video/audio file transcription
    res = transcribe_media_ro(
        in_path,
        language=lang,
        model_size=model_size,
        max_words_per_cue=max_words,
        max_chars_per_cue=max_chars,
        max_lines=max_lines,
    )
    for cue in res.get("cues", []):
        cue["style"] = style
    srt_path = getattr(args, "srt", None) or (os.path.splitext(in_path)[0] + f".{lang}.srt")
    write_srt_file(res.get("cues", []), srt_path)
    res["srt_path"] = os.path.abspath(srt_path)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    stdout_res = res if include_full else {
        "path": res["path"],
        "srt_path": res["srt_path"],
        "language": res["language"],
        "cue_count": res["cue_count"],
        "cues": compact_cues_for_llm(res.get("cues", [])),
    }
    print(json.dumps(stdout_res, indent=2, ensure_ascii=False))


_PROBED_ENCODERS = {}


def resolve_video_encoder(requested_encoder=None):
    """Probes whether the requested hardware FFmpeg encoder ('h264_amf' on Windows,
    'h264_videotoolbox' on macOS) actually works on this machine and falls back cleanly
    to 'libx264' if hardware encoding is unavailable."""
    enc = str(requested_encoder or PREFERRED_HW_ENCODER).strip()
    if enc == "auto_hw":
        enc = PREFERRED_HW_ENCODER
    if enc in _PROBED_ENCODERS:
        return _PROBED_ENCODERS[enc]
    if enc not in ("h264_amf", "h264_videotoolbox"):
        _PROBED_ENCODERS[enc] = enc
        return enc

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
        "-frames:v", "1",
        "-pix_fmt", "yuv420p",
        "-c:v", enc,
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=8)
        resolved = enc if res.returncode == 0 else "libx264"
    except Exception:
        resolved = "libx264"
    _PROBED_ENCODERS[enc] = resolved
    return resolved


EXPORT_QUALITY_PROFILES = {
    "master_max": {
        "label": "Master Max Quality (Proiector & Universal — x264 CRF 15, slow, max 80M, AAC 320k)",
        "encoder": "libx264",
        "crf": 15,
        "preset": "slow",
        "maxrate": "80M",
        "bufsize": "160M",
        "level": "5.1",
        "audio_bitrate": "320k",
    },
    "instagram_max": {
        "label": "Instagram Max Quality (x264 CRF 17, slow, max 15M, aq-mode=3, AAC 192k)",
        "encoder": "libx264",
        "crf": 17,
        "preset": "slow",
        "maxrate": "15M",
        "bufsize": "30M",
        "level": "4.1",
        "audio_bitrate": "192k",
        "x264_params": "colorprim=bt709:transfer=bt709:colormatrix=bt709:aq-mode=3:aq-strength=0.9:deblock=-1,-1",
    },
}


def resolve_export_quality(timeline_cfg=None, cli_override=None):
    """Resolves the active export quality profile ('master_max' by default, or 'instagram_max' on demand)."""
    tl = timeline_cfg or {}
    raw_name = (cli_override or tl.get("export_quality") or "master_max")
    name = str(raw_name).strip().lower()
    if name not in EXPORT_QUALITY_PROFILES:
        name = "master_max"
    prof = dict(EXPORT_QUALITY_PROFILES[name])
    prof["name"] = name
    # When CLI --quality-profile is explicitly passed, enforce profile values strictly.
    # Otherwise, allow explicit timeline JSON overrides for crf/preset/encoder if provided.
    if not cli_override:
        if "crf" in tl and tl.get("crf") is not None:
            prof["crf"] = int(tl["crf"])
        enc_preset = tl.get("x264_preset") or (
            tl.get("preset") if str(tl.get("preset", "")).strip().lower() in X264_PRESET_NAMES else None
        )
        if enc_preset:
            prof["preset"] = str(enc_preset).strip().lower()
        if tl.get("encoder"):
            prof["encoder"] = str(tl["encoder"])
    return prof


class FFmpegFramePipe:
    """Streams raw BGR24 frames directly into FFmpeg stdin using libx264 (default Master Max Quality)
    or AMD AMF hardware encoding when requested."""

    def __init__(
        self,
        output_path,
        width,
        height,
        fps,
        crf=15,
        preset="slow",
        encoder="libx264",
        maxrate="80M",
        bufsize="160M",
        level="5.1",
        x264_params=None,
        expected_frames=None,
        collect_qc=True,
    ):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.encoder = resolve_video_encoder(encoder)
        self.frame_count = 0
        self._collect_qc = bool(collect_qc)
        self._qc_step = 1 if (not expected_frames or expected_frames <= 1800) else max(1, int(expected_frames) // 900)
        self._qc_luma_means = []
        self._qc_sharpness = []
        self._qc_black_frames = []
        self._qc_overexposed_frames = []
        self._qc_abrupt_jumps = []
        self._qc_prev_luma = None
        is_vert = height >= width
        self._qc_thumb_w = 270 if is_vert else 400
        self._qc_thumb_h = int(round(self._qc_thumb_w * (height / float(max(width, 1)))))
        self._qc_thumbs = []
        if expected_frames and expected_frames > 0:
            n_th = min(12, max(int(expected_frames), 1))
            self._qc_sample_set = set(np.linspace(0, max(int(expected_frames) - 1, 0), n_th, dtype=int).tolist())
        else:
            self._qc_sample_set = None
        ffmpeg_exe = get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
        ]
        # Explicit BT.709 RGB->YUV matrix conversion so Rec.709 tags match actual chroma math (zero skin-tone shift)
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv"]
        if self.encoder == "h264_amf":
            cmd += [
                "-c:v", "h264_amf",
                "-quality", "quality",
                "-rc", "cqp",
                "-qp_i", str(crf),
                "-qp_p", str(crf),
                "-profile:v", "high",
                "-level", str(level),
                "-maxrate", str(maxrate),
                "-bufsize", str(bufsize),
                "-pix_fmt", "yuv420p",
                "-color_range", "tv",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-movflags", "+faststart",
                output_path,
            ]
        elif self.encoder == "h264_videotoolbox":
            vt_q = max(45, min(85, int(round(92 - float(crf) * 1.4))))
            cmd += [
                "-c:v", "h264_videotoolbox",
                "-q:v", str(vt_q),
                "-allow_sw", "1",
                "-profile:v", "high",
                "-level", str(level),
                "-maxrate", str(maxrate),
                "-bufsize", str(bufsize),
                "-pix_fmt", "yuv420p",
                "-color_range", "tv",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-movflags", "+faststart",
                output_path,
            ]
        else:
            cmd += [
                "-c:v", "libx264",
                "-preset", preset,
                "-crf", str(crf),
                "-maxrate", str(maxrate),
                "-bufsize", str(bufsize),
                "-profile:v", "high",
                "-level", str(level),
                "-pix_fmt", "yuv420p",
                "-color_range", "tv",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-x264-params", str(x264_params or "colorprim=bt709:transfer=bt709:colormatrix=bt709"),
                "-movflags", "+faststart",
                output_path,
            ]
        self._stderr_file = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._stderr_file)

    def write(self, frame_bgr):
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            interp = cv2.INTER_AREA if (frame_bgr.shape[1] > self.width or frame_bgr.shape[0] > self.height) else cv2.INTER_LANCZOS4
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=interp)
        idx = self.frame_count
        if self._collect_qc:
            if idx % self._qc_step == 0:
                small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                mean_l = float(np.mean(gray))
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                t_sec = round(idx / float(max(self.fps, 1.0)), 3)
                self._qc_luma_means.append(mean_l)
                self._qc_sharpness.append(lap_var)
                if mean_l < 4.0:
                    self._qc_black_frames.append({"frame": idx, "time_sec": t_sec, "luma": round(mean_l, 2)})
                if mean_l > 250.0:
                    self._qc_overexposed_frames.append({"frame": idx, "time_sec": t_sec, "luma": round(mean_l, 2)})
                if self._qc_prev_luma is not None and abs(mean_l - self._qc_prev_luma) > 65.0:
                    self._qc_abrupt_jumps.append({"frame": idx, "time_sec": t_sec, "delta_luma": round(abs(mean_l - self._qc_prev_luma), 2)})
                self._qc_prev_luma = mean_l
            take_thumb = (
                (self._qc_sample_set is not None and idx in self._qc_sample_set)
                or (self._qc_sample_set is None and len(self._qc_thumbs) < 12 and idx % max(1, int(self.fps)) == 0)
            )
            if take_thumb:
                th = cv2.resize(frame_bgr, (self._qc_thumb_w, self._qc_thumb_h), interpolation=cv2.INTER_AREA)
                t_sec = idx / float(max(self.fps, 1.0))
                cv2.rectangle(th, (0, 0), (self._qc_thumb_w, 34), (18, 18, 18), -1)
                cv2.putText(th, f"F:{idx} | {t_sec:.2f}s", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 160), 1, cv2.LINE_AA)
                cv2.rectangle(th, (0, 0), (self._qc_thumb_w - 1, self._qc_thumb_h - 1), (70, 70, 70), 1)
                self._qc_thumbs.append(th)
        self.proc.stdin.write(memoryview(np.ascontiguousarray(frame_bgr)))
        self.frame_count += 1

    def get_qc_summary(self):
        if not self._collect_qc or self.frame_count <= 0:
            return None
        return {
            "total_frames": self.frame_count,
            "fps": float(self.fps),
            "thumb_w": self._qc_thumb_w,
            "thumb_h": self._qc_thumb_h,
            "thumbs": self._qc_thumbs,
            "luma_means": self._qc_luma_means,
            "sharpness_vals": self._qc_sharpness,
            "black_frames": self._qc_black_frames,
            "overexposed_frames": self._qc_overexposed_frames,
            "abrupt_jumps": self._qc_abrupt_jumps,
        }

    def close(self):
        try:
            if self.proc.stdin:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
            ret = self.proc.wait()
            self._stderr_file.seek(0)
            stderr_bytes = self._stderr_file.read()
        finally:
            try:
                self._stderr_file.close()
            except Exception:
                pass
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr_bytes.decode('utf-8', errors='replace')}")


def prepare_clip_stream(
    clip_cfg,
    target_w,
    target_h,
    target_fps,
    global_color_grade=None,
    global_color_adjust=None,
    global_stabilize=None,
    global_motion_blur=None,
    global_auto_reframe=None,
    encoder="libx264",
):
    """Prepares a video clip stream (with optional multi-clone `layers[]` compositing,
    stabilization, dynamic auto-reframe, and optical-flow motion blur), returning (meta, norm_video_path, approx_frames, frame_generator)."""
    path = clip_cfg["path"]
    meta = inspect_media(path, detect_focus=False)
    fit_mode = clip_cfg.get("fit_mode", "smart_crop")
    focus_xy = clip_cfg.get("focus_xy", None)
    color_grade = clip_cfg.get("color_grade", global_color_grade)
    color_adjust = merge_color_adjust(global_color_adjust, clip_cfg.get("color_adjust"))
    use_color_adjust = has_active_color_adjust(color_adjust)
    clip_bw_fade = clip_cfg.get("bw_fade", None)
    title_overlay = clip_cfg.get("title_overlay", None)
    clip_stabilize = parse_stabilize_config(clip_cfg.get("stabilize", global_stabilize))
    clip_motion_blur = parse_motion_blur_config(clip_cfg.get("motion_blur", global_motion_blur))
    clip_auto_reframe = parse_auto_reframe_config(clip_cfg.get("auto_reframe", global_auto_reframe))

    # Still photo cutaway clip inside a video timeline (supports fit_mode, zoom/Ken Burns, grading, B&W fade, transitions)
    if meta["media_type"] == "photo":
        duration_sec = max(float(clip_cfg.get("duration_sec", 2.5) or 2.5), 0.1)
        total_p_frames = max(int(round(duration_sec * target_fps)), 2)
        crop_scale = float(clip_cfg.get("crop_scale", 1.0) or 1.0)
        eased_zoom_cfg = clip_cfg.get("eased_zoom", None)
        video_effect = clip_cfg.get("effect", "none")
        clip_focus_xy = focus_xy if (isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2) else (meta.get("auto_focus_xy") or (0.5, 0.45))

        def _photo_gen():
            base_frame = render_photo_clip_base_frame(
                path,
                target_w,
                target_h,
                fit_mode=fit_mode,
                focus_xy=focus_xy,
            )
            title_plate = build_title_overlay_plate(target_w, target_h, title_overlay) if title_overlay else None
            for out_idx in range(total_p_frames):
                frm = base_frame.copy()
                if crop_scale > 1.002 or eased_zoom_cfg:
                    frm = apply_eased_zoom_frame(
                        frm,
                        out_idx,
                        total_p_frames,
                        eased_zoom_cfg,
                        crop_scale=crop_scale,
                        default_focus_xy=clip_focus_xy,
                    )
                if video_effect and video_effect not in ("none", "static", "parallax_push"):
                    frm = apply_video_frame_motion(frm, out_idx, total_p_frames, effect=video_effect)
                if color_grade:
                    frm = apply_color_grade(frm, color_grade)
                if use_color_adjust:
                    frm = apply_color_adjust(frm, color_adjust, frame_idx=out_idx)
                if clip_bw_fade:
                    frm = apply_clip_bw_fade(frm, out_idx, total_p_frames, target_fps, clip_bw_fade)
                if title_plate is not None:
                    frm = composite_title_on_frame(frm, title_plate, out_idx, total_p_frames)
                yield frm

        return meta, None, total_p_frames, _photo_gen()

    # Video clip: normalize VFR/HDR/aspect into persistent NORM_CACHE_DIR so on-the-fly tweaks are instant
    start_sec = float(clip_cfg.get("start_sec", 0.0))
    duration_sec = clip_cfg.get("duration_sec", None)
    if duration_sec is not None:
        duration_sec = float(duration_sec)
    speed_factor = float(clip_cfg.get("speed", 1.0))
    speed_ramp_cfg = clip_cfg.get("speed_ramp", None)
    crop_scale = float(clip_cfg.get("crop_scale", 1.0) or 1.0)
    eased_zoom_cfg = clip_cfg.get("eased_zoom", None)
    video_effect = clip_cfg.get("effect", "none")
    mtime = int(os.path.getmtime(path))

    # When speed_ramp is enabled, decode at native source FPS (e.g. 50fps) with speed=1.0 so every real frame is preserved
    native_fps = max(int(round(float(meta.get("fps") or target_fps))), int(target_fps))
    norm_fps = native_fps if speed_ramp_cfg else target_fps
    norm_speed = 1.0 if speed_ramp_cfg else speed_factor

    # True 4K lossless crop in FFmpeg whenever static crop_scale > 1.0 (zero double-scaling);
    # dynamic eased_zoom continues to run per-frame in Python using absolute from_scale/to_scale.
    ffmpeg_crop_scale = crop_scale if (fit_mode == "smart_crop" and crop_scale > 1.002 and not eased_zoom_cfg) else 1.0
    post_crop_scale = 1.0 if ffmpeg_crop_scale > 1.002 else crop_scale

    quality_tier = "hw" if encoder in ("h264_amf", "h264_videotoolbox") else "hq"
    norm_path = compute_norm_cache_path(
        path=path,
        mtime=mtime,
        start_sec=start_sec,
        duration_sec=duration_sec,
        norm_speed=norm_speed,
        target_w=target_w,
        target_h=target_h,
        norm_fps=norm_fps,
        fit_mode=fit_mode,
        focus_xy=focus_xy,
        ffmpeg_crop_scale=ffmpeg_crop_scale,
        stabilize=clip_stabilize,
        motion_blur=clip_motion_blur,
        auto_reframe=clip_auto_reframe,
        quality_tier=quality_tier,
    )
    if clip_auto_reframe and clip_stabilize:
        print("  [warn] Both auto_reframe and stabilize are set; prioritizing stabilize.", file=sys.stderr, flush=True)
    if clip_auto_reframe and not clip_stabilize:
        stage_rf = (norm_path + ".pre_mb.mp4") if clip_motion_blur else norm_path
        if not (os.path.exists(norm_path) and os.path.getsize(norm_path) > 4096):
            reframe_and_normalize_clip(
                path,
                stage_rf,
                target_w=target_w,
                target_h=target_h,
                target_fps=norm_fps,
                start_sec=start_sec,
                duration_sec=duration_sec,
                speed_factor=norm_speed,
                crop_scale=ffmpeg_crop_scale,
                reframe_cfg=clip_auto_reframe,
                encoder=encoder,
            )
            if clip_motion_blur:
                from motion_blur import apply_motion_blur_to_video
                try:
                    apply_motion_blur_to_video(
                        input_path=stage_rf,
                        output_path=norm_path,
                        motion_blur_cfg=clip_motion_blur,
                        target_w=target_w,
                        target_h=target_h,
                        target_fps=norm_fps,
                        encoder=encoder,
                    )
                finally:
                    if os.path.exists(stage_rf):
                        try:
                            os.remove(stage_rf)
                        except OSError:
                            pass
    else:
        normalize_video_clip(
            path,
            norm_path,
            target_w=target_w,
            target_h=target_h,
            target_fps=norm_fps,
            start_sec=start_sec,
            duration_sec=duration_sec,
            speed_factor=norm_speed,
            fit_mode=fit_mode,
            focus_xy=focus_xy,
            encoder=encoder,
            crop_scale=ffmpeg_crop_scale,
            stabilize=clip_stabilize,
            motion_blur=clip_motion_blur,
        )
    if os.path.exists(norm_path):
        try:
            os.utime(norm_path, None)
        except OSError:
            pass
    cap_probe = cv2.VideoCapture(norm_path)
    src_v_frames = max(int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    cap_probe.release()

    # Optional multi-clone / masked overlay layers (stacked on top of base clip in lockstep)
    raw_layers = clip_cfg.get("layers", []) or []
    prepared_layers = []
    for lyr in raw_layers:
        lyr_path = lyr.get("path", path)
        lyr_start = float(lyr.get("start_sec", 0.0))
        lyr_dur = lyr.get("duration_sec", duration_sec)
        if lyr_dur is not None:
            lyr_dur = float(lyr_dur)
        lyr_speed = float(lyr.get("speed", norm_speed))
        lyr_fit = lyr.get("fit_mode", fit_mode)
        lyr_focus = lyr.get("focus_xy", focus_xy)
        lyr_crop = float(lyr.get("crop_scale", ffmpeg_crop_scale) or ffmpeg_crop_scale)
        lyr_stab = parse_stabilize_config(lyr.get("stabilize", clip_stabilize))
        lyr_mb = parse_motion_blur_config(lyr.get("motion_blur", clip_motion_blur))
        lyr_mtime = int(os.path.getmtime(lyr_path))
        lyr_norm_path = compute_norm_cache_path(
            path=lyr_path,
            mtime=lyr_mtime,
            start_sec=lyr_start,
            duration_sec=lyr_dur,
            norm_speed=lyr_speed,
            target_w=target_w,
            target_h=target_h,
            norm_fps=norm_fps,
            fit_mode=lyr_fit,
            focus_xy=lyr_focus,
            ffmpeg_crop_scale=lyr_crop,
            stabilize=lyr_stab,
            motion_blur=lyr_mb,
        )
        normalize_video_clip(
            lyr_path,
            lyr_norm_path,
            target_w=target_w,
            target_h=target_h,
            target_fps=norm_fps,
            start_sec=lyr_start,
            duration_sec=lyr_dur,
            speed_factor=lyr_speed,
            fit_mode=lyr_fit,
            focus_xy=lyr_focus,
            encoder=encoder,
            crop_scale=lyr_crop,
            stabilize=lyr_stab,
            motion_blur=lyr_mb,
        )
        compiled_mask = CompiledLayerMask(
            target_w,
            target_h,
            lyr.get("mask"),
            flip_x=bool(lyr.get("flip_x", False)),
            x_offset_pct=float(lyr.get("x_offset_pct", 0.0) or 0.0),
            y_offset_pct=float(lyr.get("y_offset_pct", 0.0) or 0.0),
        )
        matte_path = lyr.get("matte_path")
        if matte_path and not os.path.isabs(str(matte_path)):
            matte_path = os.path.abspath(str(matte_path))
        if compiled_mask.is_dynamic and not (matte_path and os.path.exists(str(matte_path))):
            mcfg = compiled_mask.cfg
            matte_path = extract_ai_subject_matte_video(
                lyr_norm_path,
                MATTE_CACHE_DIR,
                model_name=mcfg.get("model", "birefnet-general-lite"),
                infer_width=int(mcfg.get("infer_width", 960)),
                empty_diff_thresh=float(mcfg.get("empty_diff_thresh", 10.0)),
                empty_min_area_pct=float(mcfg.get("empty_min_area_pct", 0.0025)),
                progress_cb=lambda msg: print(f"  [matte] {msg}", file=sys.stderr, flush=True),
            )
        lyr_delay_sec = max(0.0, float(lyr.get("delay_sec", 0.0) or 0.0))
        hold_last_mode = str(lyr.get("hold_last_mode", "freeze") or "freeze").strip().lower()
        # Cap ping-pong tail buffer to <=256 MB per layer so 4K renders never OOM on 16 GB laptops
        frame_bytes = max(int(target_w) * int(target_h) * 3, 1)
        max_pp_by_ram = max(4, min(90, (256 * 1024 * 1024) // frame_bytes))
        pp_tail_frames = min(max_pp_by_ram, max(4, int(round(float(lyr.get("ping_pong_tail_sec", 0.28) or 0.28) * norm_fps))))
        pp_slow = max(1, int(lyr.get("ping_pong_slow", 2) or 2))
        prepared_layers.append({
            "norm_path": lyr_norm_path,
            "matte_path": matte_path,
            "compiled_mask": compiled_mask,
            "auto_align": bool(lyr.get("auto_align", False)),
            "match_exposure": bool(lyr.get("match_exposure", False)),
            "hold_first_frame": bool(lyr.get("hold_first_frame", True)),
            "hold_last_frame": bool(lyr.get("hold_last_frame", True)),
            "hold_last_mode": hold_last_mode,
            "pp_tail_frames": pp_tail_frames,
            "pp_slow": pp_slow,
            "delay_frames": int(round(lyr_delay_sec * norm_fps)),
        })

    ramp_mapping = build_speed_ramp_mapping(src_v_frames, norm_fps, target_fps, speed_ramp_cfg) if speed_ramp_cfg else None
    total_v_frames = len(ramp_mapping) if ramp_mapping is not None else src_v_frames
    clip_focus_xy = focus_xy if (isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2) else (meta.get("auto_focus_xy") or (0.5, 0.42))

    def _post_process_frame(frame, out_idx, title_plate):
        if post_crop_scale > 1.002 or eased_zoom_cfg:
            frame = apply_eased_zoom_frame(
                frame,
                out_idx,
                total_v_frames,
                eased_zoom_cfg,
                crop_scale=post_crop_scale,
                default_focus_xy=clip_focus_xy,
            )
        if video_effect and video_effect not in ("none", "static", "parallax_push"):
            frame = apply_video_frame_motion(frame, out_idx, total_v_frames, effect=video_effect)
        if color_grade:
            frame = apply_color_grade(frame, color_grade)
        if use_color_adjust:
            frame = apply_color_adjust(frame, color_adjust, frame_idx=out_idx)
        if clip_bw_fade:
            frame = apply_clip_bw_fade(frame, out_idx, total_v_frames, target_fps, clip_bw_fade)
        if title_plate is not None:
            frame = composite_title_on_frame(frame, title_plate, out_idx, total_v_frames)
        return frame

    def _video_gen():
        cap = cv2.VideoCapture(norm_path)
        layer_caps = []
        matte_caps = []
        layer_first = []
        matte_first = []
        layer_last = []
        matte_last = []
        layer_tail_buf = []
        layer_pp_step = []
        for pl in prepared_layers:
            lc = cv2.VideoCapture(pl["norm_path"])
            mc = cv2.VideoCapture(pl["matte_path"]) if pl["matte_path"] else None
            layer_caps.append(lc)
            matte_caps.append(mc)
            layer_first.append(None)
            matte_first.append(None)
            layer_last.append(None)
            matte_last.append(None)
            layer_tail_buf.append(deque(maxlen=pl["pp_tail_frames"]))
            layer_pp_step.append(0)
        title_plate = build_title_overlay_plate(target_w, target_h, title_overlay) if title_overlay else None

        def _composite_layers_step(base_frame, step_idx):
            if not prepared_layers:
                return base_frame
            canvas = base_frame.copy()
            for l_i, pl in enumerate(prepared_layers):
                d_fr = pl["delay_frames"]
                if step_idx < d_fr:
                    if not pl["hold_first_frame"]:
                        continue
                    if layer_first[l_i] is None:
                        ok0, lf0 = layer_caps[l_i].read()
                        if ok0 and lf0 is not None:
                            layer_first[l_i] = lf0
                            layer_last[l_i] = lf0
                        if matte_caps[l_i] is not None:
                            okm0, mf0 = matte_caps[l_i].read()
                            if okm0 and mf0 is not None:
                                matte_first[l_i] = mf0
                                matte_last[l_i] = mf0
                    lf = layer_first[l_i]
                    mf = matte_first[l_i]
                    if lf is None:
                        continue
                elif step_idx == d_fr and layer_first[l_i] is not None:
                    lf = layer_first[l_i]
                    mf = matte_first[l_i]
                else:
                    ok_l, lf = layer_caps[l_i].read()
                    mf = None
                    if matte_caps[l_i] is not None:
                        ok_m, mf_read = matte_caps[l_i].read()
                        if ok_m and mf_read is not None:
                            matte_last[l_i] = mf_read
                            mf = mf_read
                    if ok_l and lf is not None:
                        layer_last[l_i] = lf
                        if pl["hold_last_mode"] == "ping_pong":
                            layer_tail_buf[l_i].append((lf, mf))
                    elif pl["hold_last_frame"] and layer_last[l_i] is not None:
                        if pl["hold_last_mode"] == "ping_pong" and len(layer_tail_buf[l_i]) >= 3:
                            tbuf = layer_tail_buf[l_i]
                            n_tb = len(tbuf)
                            period = 2 * (n_tb - 1)
                            # Start moving backward from the last frame so there is zero jump
                            pos_f = (n_tb - 1) + (layer_pp_step[l_i] / float(pl["pp_slow"]))
                            layer_pp_step[l_i] += 1
                            p_mod = pos_f % period
                            idx_f = p_mod if p_mod <= (n_tb - 1) else (period - p_mod)
                            i0 = int(np.floor(idx_f))
                            i1 = min(i0 + 1, n_tb - 1)
                            frac = float(idx_f - i0)
                            f0, m0 = tbuf[i0]
                            f1, m1 = tbuf[i1]
                            lf = cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0.0) if frac > 0.02 else f0
                            if m0 is not None and m1 is not None:
                                mf = cv2.addWeighted(m0, 1.0 - frac, m1, frac, 0.0) if frac > 0.02 else m0
                            elif m0 is not None:
                                mf = m0
                            else:
                                mf = matte_last[l_i]
                        else:
                            lf = layer_last[l_i]
                            if mf is None and matte_last[l_i] is not None:
                                mf = matte_last[l_i]
                    else:
                        continue
                pl["compiled_mask"].composite_onto(
                    canvas,
                    lf,
                    auto_align=pl["auto_align"],
                    match_exposure=pl["match_exposure"],
                    matte_u8=mf,
                )
            return canvas

        try:
            if ramp_mapping is None:
                idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if prepared_layers:
                        frame = _composite_layers_step(frame, idx)
                    yield _post_process_frame(frame, idx, title_plate)
                    idx += 1
            else:
                # Streaming speed-ramp sampler with tiny sliding buffer (sub-frame blend + 180-deg burst motion blur)
                buf = {}
                decoded_up_to = -1
                eof = False

                def _get_src(f_i):
                    nonlocal decoded_up_to, eof
                    f_i = max(0, min(int(f_i), src_v_frames - 1))
                    while decoded_up_to < f_i and not eof:
                        ok, fr = cap.read()
                        if not ok:
                            eof = True
                            break
                        if prepared_layers:
                            fr = _composite_layers_step(fr, decoded_up_to + 1)
                        decoded_up_to += 1
                        buf[decoded_up_to] = fr
                    if f_i in buf:
                        return buf[f_i]
                    return buf.get(decoded_up_to)

                for out_idx, (src_pos, inst_spd) in enumerate(ramp_mapping):
                    i0 = int(np.floor(src_pos))
                    frac = float(src_pos - i0)
                    f0 = _get_src(i0)
                    if f0 is None:
                        break
                    if inst_spd >= 1.6:
                        f_prev = _get_src(max(0, i0 - 1))
                        f_next = _get_src(min(src_v_frames - 1, i0 + 1))
                        if f_prev is not None and f_next is not None:
                            mid = cv2.addWeighted(f_prev, 0.5, f_next, 0.5, 0)
                            frame = cv2.addWeighted(f0, 0.55, mid, 0.45, 0)
                        else:
                            frame = f0
                    elif frac > 0.05:
                        f1 = _get_src(min(src_v_frames - 1, i0 + 1))
                        frame = cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0) if f1 is not None else f0
                    else:
                        frame = f0
                    min_keep = max(0, i0 - 3)
                    for k in list(buf.keys()):
                        if k < min_keep:
                            del buf[k]
                    yield _post_process_frame(frame, out_idx, title_plate)
        finally:
            cap.release()
            for lc in layer_caps:
                lc.release()
            for mc in matte_caps:
                if mc is not None:
                    mc.release()

    return meta, norm_path, total_v_frames, _video_gen()


def _measure_loudnorm_pass1(ffmpeg_exe, master_wav_path, total_duration_sec, pre_af_chain=None):
    """Runs FFmpeg EBU R128 loudnorm Pass 1 to extract exact linear-mode calibration stats."""
    af_list = []
    if pre_af_chain:
        af_list.append(pre_af_chain)
    af_list.append("loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json")
    cmd = [
        ffmpeg_exe, "-hide_banner", "-y",
        "-i", master_wav_path,
        "-t", f"{total_duration_sec:.3f}",
        "-af", ",".join(af_list),
        "-f", "null", "-",
    ]
    try:
        ln_timeout = max(60, int(float(total_duration_sec or 0.0) * 1.5) + 30)
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=ln_timeout)
        stderr = res.stderr or ""
        j_start = stderr.rfind("{")
        j_end = stderr.rfind("}")
        if j_start != -1 and j_end > j_start:
            stats = json.loads(stderr[j_start:j_end + 1])
            vals = {}
            for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
                v = float(stats.get(k, "nan"))
                if not np.isfinite(v) or v <= -70.0 and k == "input_i":
                    return None
                vals[k] = v
            return vals
    except Exception:
        pass
    return None


def mux_master_audio_wav(
    video_only_path,
    master_wav_path,
    final_output_path,
    total_duration_sec,
    loudnorm=True,
    audio_bitrate="320k",
    voice_enhance=False,
):
    """Muxes a pre-mixed stereo master WAV track into `video_only_path` producing a universal
    MP4 (H.264 yuv420p + 48kHz AAC stereo + faststart + two-pass linear -14 LUFS loudness normalization)."""
    if not master_wav_path or not os.path.exists(master_wav_path):
        if video_only_path != final_output_path:
            os.replace(video_only_path, final_output_path)
        return

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", video_only_path,
        "-i", master_wav_path,
        "-t", f"{total_duration_sec:.3f}",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
    ]
    af_parts = []
    ve_chain = build_voice_enhance_filter(voice_enhance)
    if ve_chain:
        af_parts.append(ve_chain)
    if loudnorm and total_duration_sec >= 1.0:
        ln_stats = _measure_loudnorm_pass1(ffmpeg_exe, master_wav_path, total_duration_sec, pre_af_chain=ve_chain)
        if ln_stats:
            af_parts.append(
                f"loudnorm=I=-14:TP=-1.5:LRA=11"
                f":measured_I={ln_stats['input_i']:.2f}"
                f":measured_LRA={ln_stats['input_lra']:.2f}"
                f":measured_TP={ln_stats['input_tp']:.2f}"
                f":measured_thresh={ln_stats['input_thresh']:.2f}"
                f":offset={ln_stats['target_offset']:.2f}"
                f":linear=true"
            )
        else:
            af_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
    if af_parts:
        cmd += ["-af", ",".join(af_parts)]
    cmd += [
        "-c:a", "aac",
        "-ar", "48000",
        "-ac", "2",
        "-b:a", str(audio_bitrate),
        "-shortest",
        "-movflags", "+faststart",
        final_output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def export_instagram_cover(
    video_path,
    cover_out_path,
    cover_time_sec=None,
    cover_title=None,
    cover_top_text=None,
    cover_bottom_lines=None,
):
    """Extracts a crisp cover frame from `video_path` (with optional hook title overlay or
    Alexandra brand tilted black + forest-green banners) for Instagram Reels/Posts."""
    if cover_top_text and cover_bottom_lines:
        tools_dir = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "..", "..", "tools"))
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from generate_alexandra_cover import generate_cover
        ts = cover_time_sec
        if ts is None:
            # Pick sharpest non-boundary candidate timestamp
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                best_idx, best_sharp = 0, -1.0
                for r in (0.12, 0.28, 0.46, 0.64, 0.78):
                    c_idx = min(max(int(total * r), 0), max(total - 1, 0))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
                    ok_c, f_c = cap.read()
                    if ok_c and f_c is not None:
                        small_g = cv2.cvtColor(cv2.resize(f_c, (240, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                        sh = float(cv2.Laplacian(small_g, cv2.CV_64F).var())
                        if sh > best_sharp:
                            best_sharp, best_idx = sh, c_idx
                cap.release()
                ts = round(best_idx / float(max(fps, 1.0)), 3)
            else:
                ts = 0.0
        lines = [str(x) for x in cover_bottom_lines] if isinstance(cover_bottom_lines, (list, tuple)) else [str(cover_bottom_lines)]
        generate_cover(
            input_path=video_path,
            output_path=cover_out_path,
            top_text=str(cover_top_text),
            bottom_lines=lines,
            timestamp_sec=float(ts),
        )
        return cover_out_path if os.path.exists(cover_out_path) else None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    if cover_time_sec is None:
        # Pick the sharpest frame among 5 non-boundary candidates so cover never lands on a blurred transition
        candidates = sorted({min(max(int(total * r), 0), total - 1) for r in (0.08, 0.20, 0.36, 0.54, 0.72)})
        best_frame = None
        best_sharp = -1.0
        for c_idx in candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
            ok_c, f_c = cap.read()
            if not ok_c or f_c is None:
                continue
            small_g = cv2.cvtColor(cv2.resize(f_c, (240, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(small_g, cv2.CV_64F).var())
            if sharp > best_sharp:
                best_sharp = sharp
                best_frame = f_c
        ok, frame = (best_frame is not None), best_frame
    else:
        target_idx = min(max(int(round(float(cover_time_sec) * fps)), 0), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    if cover_title:
        h, w = frame.shape[:2]
        cfg = cover_title if isinstance(cover_title, dict) else {"text": str(cover_title), "style": "tiktok_pop", "position": "center"}
        plate = build_title_overlay_plate(w, h, cfg)
        if plate is not None:
            p_bgr, p_alpha, _ = plate
            from transitions_and_fx import fast_blend_bgr
            frame = fast_blend_bgr(p_bgr, frame, p_alpha)
    os.makedirs(os.path.dirname(os.path.abspath(cover_out_path)), exist_ok=True)
    cv2.imwrite(cover_out_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    return cover_out_path


def run_validation(video_path, timeline_cfg=None, output_json_path=None, inline_qc=None):
    """Inspects a rendered video, extracts an annotated visual contact sheet of keyframes and transitions,
    and performs automated quality checks (black frames, exposure jumps, sharpness, resolution/FPS).
    When `inline_qc` is supplied from FFmpegFramePipe, skips the redundant post-render video decode pass."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Rendered video not found: {video_path}")

    meta = inspect_media(video_path, detect_focus=False)
    w_vid = meta.get("width", 1080)
    h_vid = meta.get("height", 1920)
    if inline_qc and inline_qc.get("thumbs") and inline_qc.get("total_frames", 0) > 0:
        fps = float(inline_qc.get("fps") or meta.get("fps") or 30.0)
        total_frames = int(inline_qc["total_frames"])
        luma_means = list(inline_qc["luma_means"])
        sharpness_vals = list(inline_qc["sharpness_vals"])
        black_frames = list(inline_qc["black_frames"])
        overexposed_frames = list(inline_qc["overexposed_frames"])
        abrupt_jumps = list(inline_qc["abrupt_jumps"])
        thumb_w = int(inline_qc["thumb_w"])
        thumb_h = int(inline_qc["thumb_h"])
        thumbs = list(inline_qc["thumbs"])
    else:
        cap = cv2.VideoCapture(video_path)
        fps = meta.get("fps", 30.0) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        luma_means = []
        sharpness_vals = []
        black_frames = []
        overexposed_frames = []
        abrupt_jumps = []

        step = 1 if total_frames <= 1800 else max(1, total_frames // 900)
        prev_luma = None

        num_thumbs = min(12, max(total_frames, 1))
        sample_indices = np.linspace(0, max(total_frames - 1, 0), num_thumbs, dtype=int).tolist()
        sample_set = set(sample_indices)
        sampled_thumbs = {}

        w_vid = meta.get("width", 1080)
        h_vid = meta.get("height", 1920)
        is_vert = h_vid >= w_vid
        thumb_w = 270 if is_vert else 400
        thumb_h = int(round(thumb_w * (h_vid / max(w_vid, 1))))

        idx = 0
        while True:
            need_metrics = (idx % step == 0)
            need_thumb = (idx in sample_set)
            if not need_metrics and not need_thumb:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if need_metrics:
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                mean_l = float(np.mean(gray))
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                t_sec = round(idx / float(fps), 3)

                luma_means.append(mean_l)
                sharpness_vals.append(lap_var)

                if mean_l < 4.0:
                    black_frames.append({"frame": idx, "time_sec": t_sec, "luma": round(mean_l, 2)})
                if mean_l > 250.0:
                    overexposed_frames.append({"frame": idx, "time_sec": t_sec, "luma": round(mean_l, 2)})
                if prev_luma is not None and abs(mean_l - prev_luma) > 65.0:
                    abrupt_jumps.append({"frame": idx, "time_sec": t_sec, "delta_luma": round(abs(mean_l - prev_luma), 2)})
                prev_luma = mean_l
            if need_thumb:
                th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                t_sec = idx / float(fps)
                cv2.rectangle(th, (0, 0), (thumb_w, 34), (18, 18, 18), -1)
                label = f"F:{idx} | {t_sec:.2f}s"
                cv2.putText(th, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 160), 1, cv2.LINE_AA)
                cv2.rectangle(th, (0, 0), (thumb_w - 1, thumb_h - 1), (70, 70, 70), 1)
                sampled_thumbs[idx] = th
            idx += 1

        cap.release()
        thumbs = [sampled_thumbs[f_idx] for f_idx in sample_indices if f_idx in sampled_thumbs]

    cols = 4
    rows = max(1, int(np.ceil(len(thumbs) / float(cols))))
    sheet_canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for i, th in enumerate(thumbs):
        r = i // cols
        c = i % cols
        sheet_canvas[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = th

    base_out = os.path.splitext(output_json_path if output_json_path else video_path)[0]
    contact_sheet_path = f"{base_out}_contact_sheet.jpg"
    cv2.imwrite(contact_sheet_path, sheet_canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Check whether timeline intentionally uses black frames (dip_to_black / fade_in_sec / fade_out_sec)
    time_windows = []
    if isinstance(timeline_cfg, dict):
        fi_sec = float(timeline_cfg.get("fade_in_sec", 0.0) or 0.0)
        fo_sec = float(timeline_cfg.get("fade_out_sec", 0.0) or 0.0)
        vid_dur = total_frames / float(max(fps, 1.0))
        if fi_sec > 0:
            time_windows.append((0.0, fi_sec + 0.15))
        if fo_sec > 0:
            time_windows.append((max(0.0, vid_dur - fo_sec - 0.15), vid_dur + 0.5))
        _, trans_map, _ = compute_timeline_spans(timeline_cfg)
        for tr_ev in trans_map:
            if str(tr_ev.get("type", "")).lower() == "dip_to_black":
                t0 = float(tr_ev.get("at_sec", 0.0))
                td = float(tr_ev.get("duration_sec", 0.60))
                time_windows.append((max(0.0, t0 - 0.15), t0 + td + 0.15))

    unexpected_black_frames = []
    for bf in black_frames:
        ts = bf["time_sec"]
        if not any(a <= ts <= b for a, b in time_windows):
            unexpected_black_frames.append(bf)

    audio_qc = {"integrated_lufs": None, "true_peak_dbtp": None, "audio_clipped": False}
    if meta.get("has_audio", False):
        try:
            audio_qc = measure_audio_loudness_ebur128(video_path)
        except Exception:
            pass

    recommendations = []
    if len(unexpected_black_frames) > 0:
        recommendations.append(
            f"Detected {len(unexpected_black_frames)} black/blank frame(s) at {[b['time_sec'] for b in unexpected_black_frames[:5]]}s. "
            "Check clip start_sec/duration_sec or transition overlap."
        )
    if len(abrupt_jumps) > 2:
        recommendations.append(
            f"Detected {len(abrupt_jumps)} high luminance jump(s). Consider using 'dip_to_black', 'luma_fade', or 'crossfade' with transition_duration_sec >= 0.45."
        )
    if audio_qc.get("audio_clipped"):
        recommendations.append(
            f"Detected audio clipping (true peak {audio_qc['true_peak_dbtp']} dBTP > -0.1 dBTP). Enable loudnorm=true or reduce audio gain."
        )
    if not recommendations:
        recommendations.append("All automated signal checks passed. Inspect the contact sheet visually via read_file to verify subject framing and transition aesthetics.")

    report = {
        "passed": len(unexpected_black_frames) == 0 and total_frames > 0,
        "video_path": os.path.abspath(video_path),
        "contact_sheet_path": os.path.abspath(contact_sheet_path),
        "resolution": f"{w_vid}x{h_vid}",
        "orientation": meta.get("orientation"),
        "fps": fps,
        "duration_sec": meta.get("duration_sec"),
        "total_frames": total_frames,
        "has_audio": meta.get("has_audio", False),
        "metrics": {
            "mean_luma": round(float(np.mean(luma_means)) if luma_means else 0.0, 2),
            "mean_sharpness": round(float(np.mean(sharpness_vals)) if sharpness_vals else 0.0, 2),
            "black_frames_count": len(black_frames),
            "black_frames": black_frames[:10],
            "overexposed_frames_count": len(overexposed_frames),
            "abrupt_luma_jumps_count": len(abrupt_jumps),
            "abrupt_luma_jumps": abrupt_jumps[:10],
            "integrated_lufs": audio_qc["integrated_lufs"],
            "true_peak_dbtp": audio_qc["true_peak_dbtp"],
            "audio_clipped": audio_qc["audio_clipped"],
        },
        "recommendations": recommendations,
    }

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def _emit_progress(phase, pct, detail=""):
    """Writes machine-readable progress lines to stderr so Web UI can stream progress without polluting stdout JSON."""
    payload = {"phase": phase, "pct": int(round(max(0, min(100, pct)))), "detail": detail}
    print(f"PROGRESS:{json.dumps(payload)}", file=sys.stderr, flush=True)


def cmd_inspect_window(args):
    """Extracts an annotated frame strip around a specific timestamp `--at` seconds for fast visual review
    of transitions or subtitles at an exact moment."""
    video_path = args.video
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    meta = inspect_media(video_path, detect_focus=False)
    fps = float(meta.get("fps") or 30.0)
    cap = cv2.VideoCapture(video_path)
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    total_dur = max(float(meta.get("duration_sec") or (total_frames / fps)), 0.1)

    at_sec = max(0.0, min(float(args.at), total_dur))
    span_sec = max(float(getattr(args, "span", 1.6)), 0.2)
    half = span_sec / 2.0
    t_start = max(0.0, at_sec - half)
    t_end = min(total_dur, t_start + span_sec)
    if t_end - t_start < span_sec and t_start > 0.0:
        t_start = max(0.0, t_end - span_sec)

    start_f = max(0, min(total_frames - 1, int(round(t_start * fps))))
    end_f = max(start_f, min(total_frames - 1, int(round(t_end * fps))))
    n_req = max(2, min(int(getattr(args, "frames", 8)), 16))
    n_samples = min(n_req, max(end_f - start_f + 1, 1))
    sample_indices = np.linspace(start_f, end_f, n_samples, dtype=int).tolist()
    target_f = max(0, min(total_frames - 1, int(round(at_sec * fps))))
    closest_idx = min(range(len(sample_indices)), key=lambda i: abs(sample_indices[i] - target_f))

    w_vid = int(meta.get("width", 1080))
    h_vid = int(meta.get("height", 1920))
    is_vert = h_vid >= w_vid
    thumb_w = 270 if is_vert else 400
    thumb_h = int(round(thumb_w * (h_vid / max(w_vid, 1))))

    thumbs = []
    sampled_times = []
    for pos, f_idx in enumerate(sample_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        t_s = round(f_idx / fps, 2)
        sampled_times.append(t_s)
        is_target = (pos == closest_idx)
        header_bg = (24, 52, 84) if is_target else (18, 18, 18)
        text_col = (90, 235, 255) if is_target else (80, 255, 160)
        border_col = (80, 220, 255) if is_target else (70, 70, 70)
        cv2.rectangle(th, (0, 0), (thumb_w, 34), header_bg, -1)
        tag = "* " if is_target else ""
        label = f"{tag}{t_s:.2f}s | F:{f_idx}"
        cv2.putText(th, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 1, cv2.LINE_AA)
        cv2.rectangle(th, (0, 0), (thumb_w - 1, thumb_h - 1), border_col, 2 if is_target else 1)
        thumbs.append(th)

    cap.release()
    if not thumbs:
        raise RuntimeError(f"Could not decode frames around {at_sec}s from {video_path}")

    cols = min(4, len(thumbs))
    rows = int(np.ceil(len(thumbs) / float(cols)))
    sheet = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for i, th in enumerate(thumbs):
        r = i // cols
        c = i % cols
        sheet[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = th

    out_path = getattr(args, "output", None)
    if not out_path:
        base = os.path.splitext(video_path)[0]
        out_path = f"{base}_win_{at_sec:.2f}s.jpg"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    payload = {
        "status": "ok",
        "video_path": os.path.abspath(video_path),
        "strip_path": os.path.abspath(out_path),
        "at_sec": round(at_sec, 3),
        "span_sec": round(span_sec, 3),
        "start_sec": round(t_start, 3),
        "end_sec": round(t_end, 3),
        "frames_sampled": len(thumbs),
        "sampled_times_sec": sampled_times,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _estimate_clip_info(
    clip_cfg,
    target_w,
    target_h,
    target_fps,
    global_stabilize=None,
    global_motion_blur=None,
    global_auto_reframe=None,
    quality_tier="hq",
):
    """Lightweight pre-pass returning (meta, est_total_frames, norm_path_or_none) without rendering or FFmpeg normalization."""
    path = clip_cfg["path"]
    meta = inspect_media(path, detect_focus=False)
    if meta["media_type"] == "photo":
        duration = float(clip_cfg.get("duration_sec", 2.5))
        return meta, max(int(round(duration * target_fps)), 2), None

    start_sec = float(clip_cfg.get("start_sec", 0.0))
    dur_cfg = clip_cfg.get("duration_sec", None)
    speed_factor = max(float(clip_cfg.get("speed", 1.0)), 0.1)
    speed_ramp_cfg = clip_cfg.get("speed_ramp", None)
    crop_scale = float(clip_cfg.get("crop_scale", 1.0) or 1.0)
    eased_zoom_cfg = clip_cfg.get("eased_zoom", None)
    fit_mode = clip_cfg.get("fit_mode", "smart_crop")
    focus_xy = clip_cfg.get("focus_xy", None)
    clip_stabilize = parse_stabilize_config(clip_cfg.get("stabilize", global_stabilize))
    clip_motion_blur = parse_motion_blur_config(clip_cfg.get("motion_blur", global_motion_blur))
    clip_auto_reframe = parse_auto_reframe_config(clip_cfg.get("auto_reframe", global_auto_reframe))
    mtime = int(os.path.getmtime(path))
    native_fps = max(int(round(float(meta.get("fps") or target_fps))), int(target_fps))
    norm_fps = native_fps if speed_ramp_cfg else target_fps
    norm_speed = 1.0 if speed_ramp_cfg else speed_factor
    ffmpeg_crop_scale = crop_scale if (fit_mode == "smart_crop" and crop_scale > 1.002 and not eased_zoom_cfg) else 1.0
    norm_path = compute_norm_cache_path(
        path=path,
        mtime=mtime,
        start_sec=start_sec,
        duration_sec=dur_cfg,
        norm_speed=norm_speed,
        target_w=target_w,
        target_h=target_h,
        norm_fps=norm_fps,
        fit_mode=fit_mode,
        focus_xy=focus_xy,
        ffmpeg_crop_scale=ffmpeg_crop_scale,
        stabilize=clip_stabilize,
        motion_blur=clip_motion_blur,
        auto_reframe=clip_auto_reframe,
        quality_tier=quality_tier,
    )
    if os.path.exists(norm_path):
        cap_probe = cv2.VideoCapture(norm_path)
        cnt = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_probe.release()
        if cnt > 1:
            return meta, cnt, norm_path

    avail_dur = max(float(meta.get("duration_sec", 2.5)) - start_sec, 0.2)
    eff_dur = min(float(dur_cfg), avail_dur) if dur_cfg is not None else avail_dur
    est_frames = max(int(round((eff_dur / speed_factor) * target_fps)), 2)
    return meta, est_frames, norm_path


def cmd_render(args):
    """Renders a complete multi-clip / multi-photo timeline JSON (or fast slice via --around/--window)
    into a final MP4 video with SIMD blending, color grading, animated titles, Romanian subtitles,
    native multi-video audio crossfading, -14 LUFS loudness normalization, beat-sync support,
    and cross-platform hardware preview / libx264 master encoding."""
    t_wall_start = time.perf_counter()
    t_cpu_start = time.process_time()
    _emit_progress("init", 3, "Initializing studio pipeline...")

    with open(args.timeline, "r", encoding="utf-8-sig") as f:
        raw_tl = json.load(f)
    pre_check = check_timeline(raw_tl, resolve_fn=resolve_timeline_presets_and_questions, strict=False)
    if pre_check.get("errors"):
        raise ValueError("Timeline pre-flight check failed: " + "; ".join(pre_check["errors"]))
    for w_msg in (pre_check.get("warnings") or []):
        print(f"  [check-warn] {w_msg}", file=sys.stderr, flush=True)
    tl = resolve_timeline_presets_and_questions(raw_tl)

    if not getattr(args, "output", None):
        stem = os.path.splitext(os.path.basename(args.timeline))[0] or "export"
        args.output = os.path.join(DEFAULT_EXPORT_DIR, f"{stem}.mp4")

    clips = tl.get("clips", [])
    if not clips:
        raise ValueError("Timeline JSON must contain a non-empty 'clips' list.")

    first_meta = inspect_media(clips[0]["path"], detect_focus=False)
    target_w, target_h = resolve_resolution(tl.get("resolution", "source"), first_meta)
    target_fps = resolve_fps(tl.get("fps", "source"), first_meta)

    is_preview = bool(getattr(args, "preview", False))
    if is_preview:
        target_w = max((target_w // 4) * 2, 360)
        target_h = max((target_h // 4) * 2, 360)
        target_fps = min(target_fps, 30)

    around_sec = getattr(args, "around", None)
    slice_window_sec = max(float(getattr(args, "window", 2.5) or 2.5), 0.4)
    is_slice = around_sec is not None
    win_start_frame = None
    win_end_frame = None
    if is_slice:
        around_sec = max(0.0, float(around_sec))
        half_w = slice_window_sec / 2.0
        req_start_sec = max(0.0, around_sec - half_w)
        req_end_sec = req_start_sec + slice_window_sec
        win_start_frame = int(round(req_start_sec * target_fps))
        win_end_frame = max(win_start_frame + 2, int(round(req_end_sec * target_fps)))

    q_prof = resolve_export_quality(tl, cli_override=getattr(args, "quality_profile", None))
    export_quality_name = q_prof["name"]
    crf = int(q_prof["crf"])
    preset = str(q_prof["preset"])
    maxrate = str(q_prof["maxrate"])
    bufsize = str(q_prof["bufsize"])
    h264_level = str(q_prof["level"])
    audio_bitrate = str(q_prof["audio_bitrate"])
    requested_enc = str(q_prof["encoder"])
    if is_preview or is_slice:
        # Previews and quick slices always prefer ultra-fast OS hardware encoding
        encoder = resolve_video_encoder(PREFERRED_HW_ENCODER)
        crf = max(crf, 20)
        preset = "veryfast"
    else:
        encoder = resolve_video_encoder(requested_enc)

    # Pure-FFmpeg 10-bit single-pass fast path (zero norm_clips disk churn, zero Python frame pipe!)
    if not bool(getattr(args, "no_fast_path", False)):
        from ffmpeg_fast_path import can_use_ffmpeg_fast_path, render_ffmpeg_fast_path
        fp_ok, _fp_reason = can_use_ffmpeg_fast_path(tl, is_preview=is_preview, is_slice=is_slice)
        if fp_ok:
            _emit_progress("render", 20, f"Pure-FFmpeg 10-bit fast path ({encoder})...")
            fp_res = render_ffmpeg_fast_path(
                tl=tl,
                output_path=args.output,
                target_w=target_w,
                target_h=target_h,
                target_fps=target_fps,
                encoder=encoder,
                crf=crf,
                preset=preset,
                maxrate=maxrate,
                bufsize=bufsize,
                level=h264_level,
                x264_params=q_prof.get("x264_params"),
                audio_bitrate=audio_bitrate,
                loudnorm=bool(tl.get("loudnorm", True)),
                voice_enhance=tl.get("voice_enhance", False),
            )
            out_abs = os.path.abspath(args.output)
            out_stem = os.path.splitext(os.path.basename(out_abs))[0]
            is_default_export_dir = (
                os.path.normcase(os.path.dirname(out_abs)) == os.path.normcase(os.path.abspath(DEFAULT_EXPORT_DIR))
            )
            cover_path = None
            cover_top = getattr(args, "cover_top_text", None) or tl.get("cover_top_text")
            cover_bot = getattr(args, "cover_bottom_lines", None) or tl.get("cover_bottom_lines")
            cover_ts = getattr(args, "cover_timestamp", None)
            if cover_ts is None:
                cover_ts = tl.get("cover_time_sec", None)
            if bool(tl.get("export_cover", False)) or getattr(args, "cover", False) or (cover_top and cover_bot):
                cover_out = os.path.splitext(args.output)[0] + "_cover.jpg"
                cover_path = export_instagram_cover(
                    args.output,
                    cover_out,
                    cover_time_sec=cover_ts,
                    cover_title=tl.get("cover_title", None),
                    cover_top_text=cover_top,
                    cover_bottom_lines=cover_bot,
                )
            if is_default_export_dir:
                os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
                val_json_path = os.path.join(QC_SCRATCH_DIR, f"{out_stem}_validation.json")
            else:
                val_json_path = os.path.splitext(args.output)[0] + "_validation.json"
            _emit_progress("validate", 90, "Running quality check & generating contact sheet...")
            validation_report = run_validation(args.output, timeline_cfg=tl, output_json_path=val_json_path)
            t_render_wall = time.perf_counter() - t_wall_start
            _emit_progress("done", 100, "Fast-path render complete!")
            os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
            report_json_path = os.path.join(QC_SCRATCH_DIR, f"{out_stem}_render_report.json")
            summary = {
                "status": "ok",
                "render_engine": "ffmpeg_10bit_fast_path",
                "output_video": out_abs,
                "exported_srt": None,
                "exported_cover": os.path.abspath(cover_path) if cover_path else None,
                "export_quality": export_quality_name,
                "resolution": f"{target_w}x{target_h}",
                "fps": target_fps,
                "duration_sec": fp_res["total_duration_sec"],
                "render_wall_time_sec": round(t_render_wall, 2),
                "report_json": report_json_path.replace("\\", "/"),
                "validation": {
                    "passed": validation_report.get("passed"),
                    "contact_sheet_path": validation_report.get("contact_sheet_path"),
                    "total_frames": validation_report.get("total_frames"),
                    "metrics": validation_report.get("metrics"),
                },
            }
            with open(report_json_path, "w", encoding="utf-8") as rf:
                json.dump(summary, rf, indent=2, ensure_ascii=False)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return

    global_color_grade = tl.get("color_grade", None)
    global_color_adjust = tl.get("color_adjust", None)
    global_stabilize = tl.get("stabilize", None)
    global_motion_blur = tl.get("motion_blur", None)
    global_auto_reframe = tl.get("auto_reframe", None)
    enable_sfx = bool(tl.get("enable_transition_sfx", False))
    fade_in_tl_sec = max(0.0, float(tl.get("fade_in_sec", 0.0) or 0.0))
    fade_out_tl_sec = max(0.0, float(tl.get("fade_out_sec", 0.0) or 0.0))
    bw_fade_in_sec = max(0.0, float(tl.get("bw_fade_in_sec", 0.0) or 0.0))
    bw_fade_out_sec = max(0.0, float(tl.get("bw_fade_out_sec", 0.0) or 0.0))
    global_bw_style = str(tl.get("bw_style", "cinema") or "cinema").strip().lower()
    color_fades = tl.get("color_fades", []) or []
    pictures = list(tl.get("pictures") or []) + list(tl.get("image_overlays") or [])
    global_sub_style = tl.get("subtitle_style", "clean_minimal")
    global_sub_pos = tl.get("subtitle_position", "bottom")
    global_sub_y_pct = tl.get("subtitle_y_pct", None)
    global_sub_font = tl.get("subtitle_font", None)
    global_sub_color = tl.get("subtitle_color", None)
    global_sub_size = tl.get("subtitle_size", None)
    global_sub_max_lines = tl.get("subtitle_max_lines", None)
    zoom_moments = tl.get("zoom_moments", []) or []
    auto_subs_ro = bool(tl.get("auto_subtitles_ro", False))
    loudnorm = bool(tl.get("loudnorm", True))
    voice_enhance = tl.get("voice_enhance", False)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    audio_cfg = tl.get("audio", None)
    if isinstance(audio_cfg, dict) and "enable_transition_sfx" in audio_cfg:
        enable_sfx = bool(audio_cfg["enable_transition_sfx"])

    beat_info = None
    if bool(tl.get("beat_sync", False)) and isinstance(audio_cfg, dict) and audio_cfg.get("path") and os.path.exists(audio_cfg.get("path", "")):
        _emit_progress("beat_sync", 8, "Analyzing music beats...")
        clips, beat_info = snap_clips_to_beats(
            clips,
            audio_cfg["path"],
            audio_start_sec=float(audio_cfg.get("start_sec", 0.0)),
        )

    # Pre-prepare clips (in --around slice mode, skip heavy preparation for clips outside the target window)
    prepared_clips = []
    clip_audio_segments = []
    subtitle_cues = []
    has_top_level_subs = False

    if tl.get("subtitles_srt") and os.path.exists(str(tl.get("subtitles_srt"))):
        subtitle_cues.extend(parse_srt_file(tl["subtitles_srt"]))
        has_top_level_subs = True
    if tl.get("subtitles_from") and os.path.exists(str(tl.get("subtitles_from"))):
        with open(str(tl["subtitles_from"]), "r", encoding="utf-8-sig") as sf:
            sf_data = json.load(sf)
        sf_cues = sf_data.get("cues", sf_data.get("subtitles", sf_data if isinstance(sf_data, list) else []))
        for sc in sf_cues:
            if isinstance(sc, dict) and sc.get("text"):
                subtitle_cues.append(dict(sc))
                has_top_level_subs = True
    if isinstance(tl.get("subtitles"), list) and len(tl["subtitles"]) > 0:
        for sc in tl["subtitles"]:
            if isinstance(sc, dict) and (sc.get("text") or sc.get("image_path")):
                subtitle_cues.append(dict(sc))
                has_top_level_subs = True

    cursor_frames = 0
    prev_overlap_frames = 0
    total_expected_frames = 0

    for idx, clip_cfg in enumerate(clips):
        _emit_progress("prepare", 10 + int(20 * idx / max(len(clips), 1)), f"Preparing clip {idx + 1}/{len(clips)}...")
        next_trans = clip_cfg.get("transition_to_next")
        if isinstance(next_trans, str):
            next_trans = {"type": next_trans}
        elif not isinstance(next_trans, dict):
            next_trans = {}
        raw_t_type = str(next_trans.get("type", "none") or "none").strip().lower()
        if raw_t_type in ("none", "cut", "hard_cut", "") or idx >= len(clips) - 1:
            trans_out_type = "none"
            trans_out_sec = 0.0
        else:
            trans_out_type = raw_t_type
            default_dur = (
                0.60 if trans_out_type == "dip_to_black"
                else (0.65 if trans_out_type in ("bw_fade", "bw_dissolve")
                else (0.30 if trans_out_type.startswith("whip_pan") else 0.50))
            )
            trans_out_sec = max(0.0, float(next_trans.get("duration_sec", default_dur)))
        overlap_out = int(round(trans_out_sec * target_fps)) if trans_out_sec > 0 and idx < len(clips) - 1 else 0
        overlap_in = prev_overlap_frames

        if is_slice:
            est_meta, est_frames, _ = _estimate_clip_info(
                clip_cfg, target_w, target_h, target_fps,
                global_stabilize=global_stabilize,
                global_motion_blur=global_motion_blur,
                global_auto_reframe=global_auto_reframe,
                quality_tier=("hw" if encoder in ("h264_amf", "h264_videotoolbox") else "hq"),
            )
            est_start = max(0, cursor_frames - overlap_in)
            est_end = est_start + est_frames
            pad_f = 4
            overlaps_win = (est_end + pad_f) > win_start_frame and (est_start - pad_f) < win_end_frame
        else:
            overlaps_win = True

        if overlaps_win:
            meta, norm_path, total_c_frames, frame_gen = prepare_clip_stream(
                clip_cfg,
                target_w,
                target_h,
                target_fps,
                global_color_grade=global_color_grade,
                global_color_adjust=global_color_adjust,
                global_stabilize=global_stabilize,
                global_motion_blur=global_motion_blur,
                global_auto_reframe=global_auto_reframe,
                encoder=encoder,
            )
        else:
            meta, total_c_frames, norm_path = _estimate_clip_info(
                clip_cfg, target_w, target_h, target_fps,
                global_stabilize=global_stabilize,
                global_motion_blur=global_motion_blur,
                global_auto_reframe=global_auto_reframe,
                quality_tier=("hw" if encoder in ("h264_amf", "h264_videotoolbox") else "hq"),
            )
            frame_gen = None

        # Clamp overlap_out so short clips never lose frames or collapse transitions
        if overlap_out > 0:
            max_avail_out = max(total_c_frames - overlap_in - 2, 0)
            overlap_out = min(overlap_out, max(total_c_frames // 2 - 1, 2) if total_c_frames >= 6 else 0, max_avail_out)

        clip_start_frame = max(0, cursor_frames - overlap_in)
        clip_start_sec = round(clip_start_frame / float(target_fps), 3)
        clip_dur_sec = round(total_c_frames / float(target_fps), 3)
        fade_in_sec = round(overlap_in / float(target_fps), 3)
        fade_out_sec = round(overlap_out / float(target_fps), 3)

        is_muted_clip = bool(clip_cfg.get("mute", bool(clip_cfg.get("speed_ramp"))))
        clip_speed = float(clip_cfg.get("speed", 1.0))
        clip_src_start = float(clip_cfg.get("start_sec", 0.0))
        clip_src_dur = clip_cfg.get("duration_sec", None)
        if clip_src_dur is not None:
            clip_src_dur = float(clip_src_dur)
        if overlaps_win and meta.get("media_type") == "video" and meta.get("has_audio") and not is_muted_clip and (0.5 <= clip_speed <= 2.0):
            clip_audio_segments.append({
                "clip_index": idx,
                "source_path": clip_cfg["path"],
                "source_start_sec": clip_src_start,
                "source_duration_sec": clip_src_dur,
                "source_total_duration_sec": meta.get("duration_sec"),
                "speed_factor": clip_speed,
                "norm_path": norm_path,
                "timeline_start_sec": clip_start_sec,
                "timeline_dur_sec": clip_dur_sec,
                "fade_in_sec": fade_in_sec,
                "fade_out_sec": fade_out_sec,
                "j_cut_sec": float(clip_cfg.get("j_cut_sec", 0.0) or 0.0),
                "l_cut_sec": float(clip_cfg.get("l_cut_sec", 0.0) or 0.0),
                "volume": float(clip_cfg.get("volume", 1.0)),
                "mute": bool(clip_cfg.get("mute", False)),
            })
        # Optional unmuted audio from composite clone layers (layers default to mute=True)
        if overlaps_win:
            for l_i, lyr in enumerate(clip_cfg.get("layers", []) or []):
                if bool(lyr.get("mute", True)):
                    continue
                l_path = lyr.get("path", clip_cfg["path"])
                l_meta = inspect_media(l_path, detect_focus=False)
                l_spd = float(lyr.get("speed", clip_speed))
                if l_meta.get("has_audio") and (0.5 <= l_spd <= 2.0):
                    l_dur = lyr.get("duration_sec", clip_src_dur)
                    l_delay = max(0.0, float(lyr.get("delay_sec", 0.0) or 0.0))
                    l_tl_start = clip_start_sec + l_delay
                    l_tl_dur = max(clip_dur_sec - l_delay, 0.05)
                    if l_dur is not None:
                        l_tl_dur = min(l_tl_dur, float(l_dur) / max(l_spd, 0.1))
                    clip_audio_segments.append({
                        "clip_index": f"{idx}_L{l_i + 1}",
                        "source_path": l_path,
                        "source_start_sec": float(lyr.get("start_sec", 0.0)),
                        "source_duration_sec": float(l_dur) if l_dur is not None else None,
                        "speed_factor": l_spd,
                        "norm_path": norm_path,
                        "timeline_start_sec": l_tl_start,
                        "timeline_dur_sec": l_tl_dur,
                        "fade_in_sec": max(fade_in_sec, 0.06 if l_delay > 0 else 0.0),
                        "fade_out_sec": max(fade_out_sec, 0.06),
                        "volume": float(lyr.get("volume", 0.8)),
                        "mute": False,
                    })

        # Per-clip subtitles (or auto-transcribe Romanian speech if requested and not already covered)
        sub_win_start = round(clip_start_sec + fade_in_sec * 0.5, 3)
        sub_win_dur = round(max(clip_dur_sec - (fade_in_sec * 0.5) - (fade_out_sec * 0.5), 0.4), 3)
        clip_subs = expand_clip_subtitle_cues(clip_cfg, sub_win_start, sub_win_dur)
        if clip_subs:
            subtitle_cues.extend(clip_subs)
        elif overlaps_win and auto_subs_ro and not has_top_level_subs and meta.get("media_type") == "video" and meta.get("has_audio") and not clip_cfg.get("mute", False):
            _emit_progress("transcribe", 25, f"Transcribing Romanian speech for clip {idx + 1}...")
            tr_res = transcribe_media_ro(
                clip_cfg["path"],
                language=tl.get("subtitle_language", "ro"),
                start_offset_sec=clip_start_sec,
                clip_start_sec=clip_src_start,
                clip_duration_sec=clip_src_dur,
                max_lines=global_sub_max_lines,
            )
            for ac in tr_res.get("cues", []):
                ac["style"] = clip_cfg.get("subtitle_style", global_sub_style)
                subtitle_cues.append(ac)

        prepared_clips.append({
            "idx": idx,
            "cfg": clip_cfg,
            "trans_out_type": trans_out_type,
            "overlap_in_expected": overlap_in,
            "overlap_out": overlap_out,
            "clip_start_frame": clip_start_frame,
            "total_c_frames": total_c_frames,
            "frame_gen": frame_gen,
        })

        total_expected_frames += max(total_c_frames - overlap_in, 1)
        cursor_frames = clip_start_frame + total_c_frames
        prev_overlap_frames = overlap_out

    if auto_subs_ro:
        try:
            from audio_engine import unload_whisper_models
            unload_whisper_models()
        except Exception:
            pass

    if is_slice:
        win_end_frame = min(win_end_frame, max(total_expected_frames, 2))
        if win_start_frame >= win_end_frame:
            win_start_frame = max(0, win_end_frame - max(int(round(slice_window_sec * target_fps)), 2))
        slice_expected_frames = max(win_end_frame - win_start_frame, 1)
    else:
        slice_expected_frames = max(total_expected_frames, 1)

    broll_items = list(tl.get("b_roll") or []) + list(tl.get("video_overlays") or [])
    if broll_items:
        clip_audio_segments.extend(compute_broll_audio_segments(broll_items))

    has_music = bool(audio_cfg and isinstance(audio_cfg, dict) and audio_cfg.get("path") and os.path.exists(audio_cfg.get("path", "")))
    has_sfx_events = bool(tl.get("sfx_events"))
    needs_audio_mux = has_music or bool(clip_audio_segments) or has_sfx_events or (enable_sfx and len(clips) > 1)

    transition_log = []
    with tempfile.TemporaryDirectory(prefix="vstudio_") as temp_dir:
        video_target_path = args.output if not needs_audio_mux else os.path.join(temp_dir, "video_only.mp4")
        pipe = FFmpegFramePipe(
            video_target_path,
            target_w,
            target_h,
            target_fps,
            crf=crf,
            preset=preset,
            encoder=encoder,
            maxrate=maxrate,
            bufsize=bufsize,
            level=h264_level,
            x264_params=q_prof.get("x264_params"),
            expected_frames=slice_expected_frames,
            collect_qc=True,
        )
        last_pct_emitted = -1
        abs_frame_idx = 0
        detected_face_xy = None

        fade_in_frames = int(round(fade_in_tl_sec * target_fps))
        fade_out_frames = int(round(fade_out_tl_sec * target_fps))
        bw_in_frames = int(round(bw_fade_in_sec * target_fps))
        bw_out_frames = int(round(bw_fade_out_sec * target_fps))
        pre_zooms = [z for z in zoom_moments if not z.get("after_subtitles")] if zoom_moments else []
        post_zooms = [z for z in zoom_moments if z.get("after_subtitles")] if zoom_moments else []
        pre_color_fades = [c for c in color_fades if isinstance(c, dict) and not c.get("after_subtitles")] if color_fades else []
        post_color_fades = [c for c in color_fades if isinstance(c, dict) and c.get("after_subtitles")] if color_fades else []
        below_sub_pictures = [
            p for p in pictures
            if isinstance(p, dict) and str(p.get("z_order", "below_subtitles") or "below_subtitles").strip().lower() != "above_subtitles"
        ]
        above_sub_pictures = [
            p for p in pictures
            if isinstance(p, dict) and str(p.get("z_order", "") or "").strip().lower() == "above_subtitles"
        ]
        below_sub_broll = BRollOverlayManager(
            broll_items, target_w, target_h, global_color_adjust=global_color_adjust, z_filter="below_subtitles"
        )
        above_sub_broll = BRollOverlayManager(
            broll_items, target_w, target_h, global_color_adjust=global_color_adjust, z_filter="above_subtitles"
        )

        def _write_frame(frm):
            nonlocal last_pct_emitted, abs_frame_idx, detected_face_xy
            in_win = (not is_slice) or (win_start_frame <= abs_frame_idx < win_end_frame)
            if in_win:
                t_now = abs_frame_idx / float(target_fps)
                if pre_zooms:
                    if detected_face_xy is None:
                        fallback_xy = first_meta.get("auto_focus_xy") or (0.5, 0.38)
                        detected_face_xy = detect_face_center_norm(frm, fallback_xy=fallback_xy)
                    frm = apply_zoom_moments(frm, t_now, pre_zooms, default_focus_xy=detected_face_xy)
                if pre_color_fades:
                    frm = apply_color_fades(frm, t_now, pre_color_fades)
                # Optional timeline-level intro B&W-to-color bloom / outro color-to-B&W fade
                tl_bw_amt = 0.0
                if bw_in_frames > 0 and abs_frame_idx < bw_in_frames:
                    u = abs_frame_idx / float(max(bw_in_frames, 1))
                    tl_bw_amt = max(tl_bw_amt, 1.0 - (u * u * u * (u * (u * 6.0 - 15.0) + 10.0)))
                if bw_out_frames > 0 and total_expected_frames > 0:
                    rem_bw = total_expected_frames - 1 - abs_frame_idx
                    if rem_bw < bw_out_frames:
                        u = max(0.0, 1.0 - (rem_bw / float(max(bw_out_frames, 1))))
                        tl_bw_amt = max(tl_bw_amt, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
                if tl_bw_amt > 0.002:
                    frm = apply_bw_blend(frm, tl_bw_amt, bw_style=global_bw_style)
                if below_sub_broll:
                    frm = below_sub_broll.composite(frm, t_now, frame_idx=abs_frame_idx)
                if below_sub_pictures:
                    frm = composite_pictures_on_frame(frm, t_now, below_sub_pictures)
                if subtitle_cues:
                    frm = composite_subtitle_on_frame(
                        frm,
                        t_now,
                        subtitle_cues,
                        default_style=global_sub_style,
                        default_position=global_sub_pos,
                        default_y_pct=global_sub_y_pct,
                        default_font=global_sub_font,
                        default_color=global_sub_color,
                        default_size=global_sub_size,
                        default_max_lines=global_sub_max_lines,
                    )
                if above_sub_pictures:
                    frm = composite_pictures_on_frame(frm, t_now, above_sub_pictures)
                if above_sub_broll:
                    frm = above_sub_broll.composite(frm, t_now, frame_idx=abs_frame_idx)
                if post_color_fades:
                    frm = apply_color_fades(frm, t_now, post_color_fades)
                if post_zooms:
                    frm = apply_zoom_moments(frm, t_now, post_zooms, default_focus_xy=(0.5, 0.48))
                # Optional cinema intro fade-in from black / outro fade-out to black
                fade_gain = 1.0
                if fade_in_frames > 0 and abs_frame_idx < fade_in_frames:
                    u = (abs_frame_idx + 1) / float(fade_in_frames + 1)
                    fade_gain = min(fade_gain, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
                if fade_out_frames > 0 and total_expected_frames > 0:
                    rem = total_expected_frames - 1 - abs_frame_idx
                    if rem < fade_out_frames:
                        u = max(0.0, (rem + 1) / float(fade_out_frames + 1))
                        fade_gain = min(fade_gain, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
                if fade_gain < 0.999:
                    frm = cv2.convertScaleAbs(frm, alpha=float(fade_gain), beta=0)
                pipe.write(frm)
                pct = 30 + int(52 * min(pipe.frame_count / float(slice_expected_frames), 1.0))
                if pct >= last_pct_emitted + 5:
                    last_pct_emitted = pct
                    _emit_progress("render", pct, f"Rendering frame {pipe.frame_count}/{slice_expected_frames}...")
            abs_frame_idx += 1

        prev_tail = []
        prev_trans_type = "crossfade"

        try:
            for pc in prepared_clips:
                idx = pc["idx"]
                expected_in = pc["overlap_in_expected"]
                overlap_out = pc["overlap_out"]
                trans_out_type = pc["trans_out_type"]
                frame_iter = pc["frame_gen"]

                if frame_iter is None:
                    prev_tail = []
                    prev_trans_type = trans_out_type
                    abs_frame_idx = pc["clip_start_frame"] + pc["total_c_frames"] - overlap_out
                    if is_slice and pc["clip_start_frame"] >= win_end_frame:
                        break
                    continue

                overlap_in = len(prev_tail)
                # If the preceding clip was skipped before win_start_frame, advance cleanly past trans_in
                skip_head = expected_in if (overlap_in == 0 and expected_in > 0) else 0
                if skip_head > 0:
                    abs_frame_idx = pc["clip_start_frame"] + expected_in

                head_buf = []
                rolling_tail = deque()
                local_i = 0

                for frame in frame_iter:
                    if local_i < skip_head:
                        local_i += 1
                        continue
                    local_i += 1

                    if len(head_buf) < overlap_in:
                        head_buf.append(frame)
                        if len(head_buf) == overlap_in:
                            t_start_sec = round(abs_frame_idx / float(target_fps), 3)
                            n_blended = 0
                            for bf in render_transition_frames(prev_tail, head_buf, trans_type=prev_trans_type):
                                _write_frame(bf)
                                n_blended += 1
                            transition_log.append({
                                "from_clip": idx - 1,
                                "to_clip": idx,
                                "type": prev_trans_type,
                                "start_sec": t_start_sec,
                                "duration_sec": round(n_blended / float(target_fps), 3),
                                "frames": n_blended,
                            })
                        continue

                    if overlap_out > 0:
                        rolling_tail.append(frame)
                        if len(rolling_tail) > overlap_out:
                            _write_frame(rolling_tail.popleft())
                    else:
                        _write_frame(frame)

                if len(head_buf) < overlap_in and len(head_buf) > 0:
                    t_start_sec = round(abs_frame_idx / float(target_fps), 3)
                    n_blended = 0
                    for bf in render_transition_frames(prev_tail[:len(head_buf)], head_buf, trans_type=prev_trans_type):
                        _write_frame(bf)
                        n_blended += 1
                    transition_log.append({
                        "from_clip": idx - 1,
                        "to_clip": idx,
                        "type": prev_trans_type,
                        "start_sec": t_start_sec,
                        "duration_sec": round(n_blended / float(target_fps), 3),
                        "frames": n_blended,
                    })

                prev_tail = list(rolling_tail)
                prev_trans_type = trans_out_type
                if is_slice and abs_frame_idx >= win_end_frame and len(prev_tail) == 0:
                    break

            for f in prev_tail:
                _write_frame(f)
        finally:
            for pc in prepared_clips:
                fg = pc.get("frame_gen")
                if fg is not None:
                    try:
                        fg.close()
                    except Exception:
                        pass
            below_sub_broll.close_all()
            above_sub_broll.close_all()
            pipe.close()

        total_dur = round(pipe.frame_count / float(target_fps), 3)
        if total_dur <= 0.0:
            raise RuntimeError("Render produced 0 video frames. Check clip start_sec/duration_sec or --around window.")
        slice_start_sec = round((win_start_frame or 0) / float(target_fps), 3)
        slice_end_sec = round(slice_start_sec + total_dur, 3)

        if needs_audio_mux and total_dur > 0.0:
            _emit_progress("audio", 85, "Mixing master audio, SFX, and loudness...")
            raw_master_wav = os.path.join(temp_dir, "studio_master_audio_raw.wav")
            master_wav_path = os.path.join(temp_dir, "studio_master_audio.wav")
            sfx_vol = float(tl.get("sfx_volume", 0.36))
            audio_mix_dur = slice_end_sec if is_slice else total_dur
            wrote_audio = build_timeline_master_audio(
                clip_audio_segments=clip_audio_segments,
                transition_log=transition_log,
                audio_cfg=audio_cfg,
                total_duration_sec=audio_mix_dur,
                output_wav_path=raw_master_wav,
                enable_sfx=enable_sfx,
                sfx_volume=sfx_vol,
                audio_mutes=tl.get("audio_mutes"),
                sfx_events=tl.get("sfx_events"),
                voice_enhance=voice_enhance,
            )
            if wrote_audio:
                if is_slice and slice_start_sec > 0.0:
                    subprocess.run([
                        get_ffmpeg_exe(), "-y",
                        "-ss", f"{slice_start_sec:.3f}",
                        "-t", f"{total_dur:.3f}",
                        "-i", raw_master_wav,
                        "-c:a", "pcm_s16le",
                        master_wav_path,
                    ], check=True, capture_output=True)
                else:
                    master_wav_path = raw_master_wav
                mux_master_audio_wav(
                    video_target_path,
                    master_wav_path,
                    args.output,
                    total_dur,
                    loudnorm=loudnorm,
                    audio_bitrate=audio_bitrate,
                    voice_enhance=False,
                )
                if os.path.exists(video_target_path) and video_target_path != args.output:
                    os.remove(video_target_path)
            else:
                if os.path.exists(video_target_path) and video_target_path != args.output:
                    os.replace(video_target_path, args.output)

    out_abs = os.path.abspath(args.output)
    out_stem = os.path.splitext(os.path.basename(out_abs))[0]
    is_default_export_dir = (
        os.path.normcase(os.path.dirname(out_abs)) == os.path.normcase(os.path.abspath(DEFAULT_EXPORT_DIR))
    )

    srt_export_path = None
    if subtitle_cues and not is_slice:
        if is_default_export_dir:
            os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
            srt_export_path = os.path.join(QC_SCRATCH_DIR, f"{out_stem}.ro.srt")
        else:
            srt_export_path = os.path.splitext(args.output)[0] + ".ro.srt"
        write_srt_file([c for c in subtitle_cues if c.get("text")], srt_export_path)

    cover_path = None
    cover_top = getattr(args, "cover_top_text", None) or tl.get("cover_top_text")
    cover_bot = getattr(args, "cover_bottom_lines", None) or tl.get("cover_bottom_lines")
    cover_ts = getattr(args, "cover_timestamp", None)
    if cover_ts is None:
        cover_ts = tl.get("cover_time_sec", None)
    if (bool(tl.get("export_cover", False)) or getattr(args, "cover", False) or (cover_top and cover_bot)) and not is_slice:
        cover_out = os.path.splitext(args.output)[0] + "_cover.jpg"
        cover_path = export_instagram_cover(
            args.output,
            cover_out,
            cover_time_sec=cover_ts,
            cover_title=tl.get("cover_title", None),
            cover_top_text=cover_top,
            cover_bottom_lines=cover_bot,
        )

    t_render_wall = time.perf_counter() - t_wall_start
    t_render_cpu = time.process_time() - t_cpu_start
    logical_cores = os.cpu_count() or 16
    avg_cpu_pct = round(min(100.0, (t_render_cpu / max(t_render_wall * logical_cores, 1e-6)) * 100.0), 1)

    _emit_progress("validate", 94, "Running quality check & generating contact sheet...")
    if is_default_export_dir:
        os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
        val_json_path = os.path.join(QC_SCRATCH_DIR, f"{out_stem}_validation.json")
    else:
        val_json_path = os.path.splitext(args.output)[0] + "_validation.json"
    validation_report = run_validation(
        args.output,
        timeline_cfg=tl,
        output_json_path=val_json_path,
        inline_qc=pipe.get_qc_summary(),
    )
    from transitions_and_fx import unload_subject_relight_cache
    unload_subject_relight_cache()
    prune_norm_cache()
    _emit_progress("done", 100, "Render complete!")

    summary = {
        "status": "ok",
        "output_video": os.path.abspath(args.output),
        "exported_srt": os.path.abspath(srt_export_path) if srt_export_path else None,
        "exported_cover": os.path.abspath(cover_path) if cover_path else None,
        "export_quality": export_quality_name,
        "crf": crf,
        "preset": preset,
        "maxrate": maxrate,
        "audio_bitrate": audio_bitrate,
        "preview_mode": bool(getattr(args, "preview", False)),
        "slice": {
            "around_sec": round(around_sec, 3),
            "window_sec": round(slice_window_sec, 3),
            "start_sec": slice_start_sec,
            "end_sec": slice_end_sec,
        } if is_slice else None,
        "resolution": f"{target_w}x{target_h}",
        "fps": target_fps,
        "duration_sec": total_dur,
        "total_frames": pipe.frame_count,
        "video_clip_audio_tracks_mixed": len(clip_audio_segments),
        "subtitle_cues_rendered": len(subtitle_cues),
        "subtitle_style": global_sub_style if subtitle_cues else None,
        "transition_sfx_enabled": enable_sfx,
        "loudnorm_enabled": loudnorm,
        "voice_enhance": voice_enhance if voice_enhance else False,
        "beat_sync": {"enabled": bool(beat_info), "estimated_bpm": beat_info.get("estimated_bpm")} if beat_info else None,
        "color_grade": global_color_grade or "per_clip",
        "hardware_telemetry": {
            "render_wall_time_sec": round(t_render_wall, 2),
            "effective_render_fps": round(pipe.frame_count / max(t_render_wall, 1e-3), 1),
            "process_cpu_time_sec": round(t_render_cpu, 2),
            "avg_system_cpu_load_pct": avg_cpu_pct,
            "video_encoder": (
            f"{pipe.encoder} ({HW_ENCODER_LABEL})"
            if pipe.encoder in ("h264_amf", "h264_videotoolbox")
            else pipe.encoder
        ),
            "frame_compositor": f"OpenCV SIMD + ONNX ({','.join(get_onnx_providers())})",
        },
        "transitions_rendered": transition_log,
        "validation": validation_report,
    }
    # Save full diagnostics to scratch report JSON; print ultra-compact stdout by default (--verbose for full)
    os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
    report_json_path = os.path.join(QC_SCRATCH_DIR, f"{out_stem}_render_report.json")
    try:
        with open(report_json_path, "w", encoding="utf-8") as rf:
            json.dump(summary, rf, indent=2, ensure_ascii=False)
    except Exception:
        report_json_path = None

    if getattr(args, "verbose", False):
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        compact_summary = {
            "status": "ok",
            "output_video": summary["output_video"],
            "resolution": summary["resolution"],
            "fps": summary["fps"],
            "duration_sec": summary["duration_sec"],
            "render_wall_time_sec": round(t_render_wall, 2),
            "exported_srt": summary["exported_srt"],
            "exported_cover": summary["exported_cover"],
            "report_json": os.path.abspath(report_json_path).replace("\\", "/") if report_json_path else None,
            "validation": {
                "passed": validation_report.get("passed", False),
                "contact_sheet_path": validation_report.get("contact_sheet_path"),
                "total_frames": validation_report.get("total_frames", 0),
                "metrics": {
                    "black_frames_count": validation_report.get("metrics", {}).get("black_frames_count", 0),
                    "mean_luma": validation_report.get("metrics", {}).get("mean_luma", 0.0),
                    "integrated_lufs": validation_report.get("metrics", {}).get("integrated_lufs"),
                    "true_peak_dbtp": validation_report.get("metrics", {}).get("true_peak_dbtp"),
                    "audio_clipped": validation_report.get("metrics", {}).get("audio_clipped", False),
                },
            },
        }
        print(json.dumps(compact_summary, indent=2, ensure_ascii=False))


def compute_timeline_spans(timeline):
    """Computes exact timeline spans (clips[], transitions[], total_duration_sec) from a Timeline dict."""
    clips = timeline.get("clips", [])
    cursor = 0.0
    prev_ov = 0.0
    clip_map = []
    trans_map = []
    for idx, c in enumerate(clips):
        speed = max(float(c.get("speed", 1.0) or 1.0), 0.1)
        raw_dur = c.get("duration_sec", None)
        if raw_dur is not None:
            src_dur = float(raw_dur)
        elif c.get("path") and os.path.exists(str(c["path"])):
            c_meta = inspect_media(str(c["path"]), detect_focus=False)
            src_dur = max(float(c_meta.get("duration_sec", 2.0)) - float(c.get("start_sec", 0.0) or 0.0), 0.2)
        else:
            src_dur = 2.0
        dur = src_dur / speed
        tr = c.get("transition_to_next")
        if isinstance(tr, str):
            tr = {"type": tr}
        elif not isinstance(tr, dict):
            tr = {}
        raw_t_type = str(tr.get("type", "none") or "none").strip().lower()
        if raw_t_type in ("none", "cut", "hard_cut", "") or idx >= len(clips) - 1:
            ov_out = 0.0
        else:
            def_d = 0.60 if raw_t_type == "dip_to_black" else (0.65 if raw_t_type in ("bw_fade", "bw_dissolve") else (0.30 if raw_t_type.startswith("whip_pan") else 0.50))
            ov_out = max(0.0, float(tr.get("duration_sec", def_d)))
        ov_out = min(ov_out, max(dur * 0.45, 0.1), max(dur - prev_ov - 0.1, 0.0)) if ov_out > 0 else 0.0
        start_s = round(max(0.0, cursor - prev_ov), 2)
        end_s = round(start_s + dur, 2)
        clip_map.append({
            "index": idx,
            "file": os.path.basename(c.get("path", "")),
            "start_sec": start_s,
            "end_sec": end_s,
            "duration_sec": round(dur, 2),
            "effect": c.get("effect"),
            "fit_mode": c.get("fit_mode", "smart_crop"),
            "subtitle_text": c.get("subtitle_text", ""),
        })
        if idx < len(clips) - 1 and ov_out > 0:
            trans_map.append({
                "between_clips": [idx, idx + 1],
                "at_sec": round(max(start_s, end_s - ov_out), 2),
                "type": tr.get("type", "crossfade"),
                "duration_sec": round(ov_out, 2),
            })
        cursor = end_s
        prev_ov = ov_out
    return clip_map, trans_map, round(cursor, 2)


def patch_timeline_at(
    timeline,
    at_sec,
    transition=None,
    transition_duration=None,
    subtitle=None,
    effect=None,
    fit_mode=None,
    clip_duration=None,
    title=None,
    title_subtitle=None,
):
    """Applies semantic edits at a specific timeline timestamp (e.g. 'transition at 8.0s' or 'subtitle at 15.0s')."""
    clips = timeline.get("clips", [])
    if not clips:
        raise ValueError("Timeline contains no clips.")

    at_val = float(at_sec)
    clip_map, trans_map, _ = compute_timeline_spans(timeline)

    # Resolve nearest clip covering at_val
    clip_idx = len(clips) - 1
    for cm in clip_map:
        if cm["start_sec"] <= at_val <= cm["end_sec"]:
            clip_idx = cm["index"]
            break
    else:
        clip_idx = min(clip_map, key=lambda cm: min(abs(at_val - cm["start_sec"]), abs(at_val - cm["end_sec"])))["index"]

    # Resolve nearest transition seam (even if clip boundary isn't currently overlapping)
    seam_idx = None
    if len(clips) >= 2:
        seam_candidates = []
        for idx in range(len(clips) - 1):
            seam_t = next((t["at_sec"] for t in trans_map if t["between_clips"][0] == idx), clip_map[idx]["end_sec"])
            seam_candidates.append((idx, seam_t))
        seam_idx = min(seam_candidates, key=lambda pair: abs(at_val - pair[1]))[0]

    changes = []
    if transition is not None or transition_duration is not None:
        if seam_idx is None:
            raise ValueError("Need at least 2 clips to modify a transition.")
        cur_tr = clips[seam_idx].get("transition_to_next") or {"type": "crossfade", "duration_sec": 0.45}
        if isinstance(cur_tr, str):
            cur_tr = {"type": cur_tr, "duration_sec": 0.45}
        if transition is not None:
            cur_tr["type"] = transition
        if transition_duration is not None:
            cur_tr["duration_sec"] = round(float(transition_duration), 2)
        clips[seam_idx]["transition_to_next"] = cur_tr
        changes.append(f"transition[{seam_idx}->{seam_idx + 1}]={cur_tr['type']} ({cur_tr['duration_sec']}s)")

    if subtitle is not None:
        patched_cue = False
        for cue in timeline.get("subtitles", []) or []:
            if float(cue.get("start_sec", 0)) <= at_val <= float(cue.get("end_sec", 0)):
                cue["text"] = subtitle
                patched_cue = True
                changes.append(f"subtitle_cue[{cue.get('start_sec')}-{cue.get('end_sec')}s]")
                break
        if not patched_cue:
            if subtitle == "":
                clips[clip_idx].pop("subtitle_text", None)
            else:
                clips[clip_idx]["subtitle_text"] = subtitle
            changes.append(f"clip[{clip_idx}].subtitle_text")

    if effect is not None:
        clips[clip_idx]["effect"] = effect
        changes.append(f"clip[{clip_idx}].effect={effect}")

    if fit_mode is not None:
        clips[clip_idx]["fit_mode"] = fit_mode
        changes.append(f"clip[{clip_idx}].fit_mode={fit_mode}")

    if clip_duration is not None:
        clips[clip_idx]["duration_sec"] = round(max(0.4, float(clip_duration)), 2)
        changes.append(f"clip[{clip_idx}].duration_sec={clips[clip_idx]['duration_sec']}")

    if title is not None or title_subtitle is not None:
        cur_to = clips[clip_idx].get("title_overlay")
        if not isinstance(cur_to, dict):
            cur_to = {"text": str(cur_to or ""), "subtitle": "", "style": "editorial_serif", "position": "bottom"}
        if title is not None:
            cur_to["text"] = title
        if title_subtitle is not None:
            cur_to["subtitle"] = title_subtitle
        clips[clip_idx]["title_overlay"] = cur_to
        changes.append(f"clip[{clip_idx}].title_overlay")

    new_clips, new_trans, total_dur = compute_timeline_spans(timeline)
    return {
        "status": "ok",
        "at_sec": round(at_val, 2),
        "patched_clip_index": clip_idx,
        "patched_seam_index": seam_idx,
        "changes": changes,
        "total_duration_sec": total_dur,
        "clips": new_clips,
        "transitions": new_trans,
        "timeline": timeline,
    }


def cmd_patch_at(args):
    """Applies a targeted edit at a timeline timestamp (--at <sec>) and optionally renders a fast slice."""
    tl_path = os.path.abspath(args.timeline)
    with open(tl_path, "r", encoding="utf-8-sig") as f:
        tl = json.load(f)

    res = patch_timeline_at(
        tl,
        at_sec=args.at,
        transition=getattr(args, "transition", None),
        transition_duration=getattr(args, "transition_duration", None),
        subtitle=getattr(args, "subtitle", None),
        effect=getattr(args, "effect", None),
        fit_mode=getattr(args, "fit_mode", None),
        clip_duration=getattr(args, "clip_duration", None),
        title=getattr(args, "title", None),
        title_subtitle=getattr(args, "title_subtitle", None),
    )

    tl_dir = os.path.dirname(tl_path) or "."
    fd, tmp_p = tempfile.mkstemp(prefix=".tl_patch_", suffix=".tmp", dir=tl_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(res["timeline"], f, indent=2, ensure_ascii=False)
        os.replace(tmp_p, tl_path)
    except Exception:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass
        raise

    slice_out = getattr(args, "render_slice", None)
    if slice_out:
        render_ns = argparse.Namespace(
            timeline=tl_path,
            output=slice_out,
            preview=True,
            cover=False,
            around=float(args.at),
            window=float(getattr(args, "window", 2.5)),
        )
        cmd_render(render_ns)
        return

    out_summary = {k: v for k, v in res.items() if k != "timeline"}
    out_summary["timeline_path"] = tl_path.replace("\\", "/")
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))


def cmd_validate(args):
    """Standalone validation command for any rendered MP4 video."""
    out_json = getattr(args, "output", None)
    if not out_json:
        stem = os.path.splitext(os.path.basename(os.path.abspath(args.video)))[0] or "video"
        os.makedirs(QC_SCRATCH_DIR, exist_ok=True)
        out_json = os.path.join(QC_SCRATCH_DIR, f"{stem}_validation.json")
    report = run_validation(args.video, output_json_path=out_json)
    print(json.dumps(report, indent=2))


def cmd_stabilize(args):
    """One-shot Cinema L1 Optimal-Path optical stabilization for a single video clip.
    Preserves original resolution/fps by default, keeps audio (-14 LUFS), and reports
    before/after optical jitter reduction."""
    in_path = os.path.abspath(args.input)
    meta = inspect_media(in_path, detect_focus=False)
    stem = os.path.splitext(os.path.basename(in_path))[0]
    mode = str(args.mode or "cinema").strip().lower()
    crop_scale = float(args.crop_scale) if args.crop_scale is not None else STABILIZE_MODES.get(mode, STABILIZE_MODES["cinema"])["crop_scale"]

    out_path = args.output
    if not out_path:
        tag = f"{int(round(crop_scale * 100))}x"
        out_path = os.path.join(DEFAULT_EXPORT_DIR, f"{stem}_stabilized_{mode}_{tag}.mp4")
    out_path = os.path.abspath(out_path)

    res_choice = str(args.resolution or "source").strip().lower()
    fps_raw = str(args.fps or "source").strip().lower()
    fps_val = "source" if fps_raw == "source" else int(round(float(fps_raw)))

    tl_obj = {
        "resolution": res_choice,
        "fps": fps_val,
        "export_quality": str(args.quality_profile or "master_max"),
        "color_grade": "none",
        "loudnorm": not bool(getattr(args, "no_loudnorm", False)),
        "stabilize": {
            "mode": mode,
            "crop_scale": crop_scale,
        },
        "clips": [
            {
                "path": in_path,
                "start_sec": float(getattr(args, "start_sec", 0.0) or 0.0),
                "duration_sec": float(args.duration_sec) if getattr(args, "duration_sec", None) is not None else None,
            }
        ],
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(tl_obj, tf, indent=2)
        tmp_tl_path = tf.name

    try:
        # Measure raw optical shake before render (on same trimmed window)
        raw_tr = extract_camera_motion(
            in_path,
            src_w=int(meta["width"]),
            src_h=int(meta["height"]),
            start_sec=tl_obj["clips"][0]["start_sec"],
            duration_sec=tl_obj["clips"][0]["duration_sec"],
            target_fps=None if fps_val == "source" else fps_val,
            proxy_w=640,
        )
        raw_shake = compute_shake_metrics(raw_tr)

        render_ns = argparse.Namespace(
            timeline=tmp_tl_path,
            output=out_path,
            preview=bool(getattr(args, "preview", False)),
            cover=False,
            around=None,
            window=2.5,
            quality_profile=args.quality_profile,
        )
        cmd_render(render_ns)

        # Measure stabilized output optical shake for objective verification
        out_meta = inspect_media(out_path, detect_focus=False)
        stab_tr = extract_camera_motion(
            out_path,
            src_w=int(out_meta["width"]),
            src_h=int(out_meta["height"]),
            proxy_w=640,
        )
        stab_shake = compute_shake_metrics(stab_tr)

        def _red_pct(before, after):
            if before <= 1e-6:
                return 0.0
            return round((1.0 - after / before) * 100.0, 1)

        summary = {
            "stabilization_summary": {
                "input": in_path,
                "output": out_path,
                "mode": mode,
                "crop_scale": round(crop_scale, 3),
                "resolution": f"{out_meta['width']}x{out_meta['height']}",
                "fps": out_meta["fps"],
                "raw_shake": raw_shake,
                "stabilized_shake": stab_shake,
                "jitter_reduction_pct": {
                    "x_accel": _red_pct(raw_shake["rms_acc_x_1080px"], stab_shake["rms_acc_x_1080px"]),
                    "y_accel": _red_pct(raw_shake["rms_acc_y_1080px"], stab_shake["rms_acc_y_1080px"]),
                    "roll_deg": _red_pct(raw_shake["rms_rot_acc_deg"], stab_shake["rms_rot_acc_deg"]),
                },
            }
        }
        print(json.dumps(summary, indent=2))
    finally:
        if os.path.exists(tmp_tl_path):
            try:
                os.remove(tmp_tl_path)
            except OSError:
                pass


def cmd_motion_blur(args):
    """One-shot optical-flow cinema motion blur for a single clip (restores natural 180-deg shutter
    on high-shutter daylight footage like 50fps @ 1/500s). Supports --compare split-screen QC."""
    in_path = os.path.abspath(args.input)
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Input video not found: {in_path}")

    meta = inspect_media(in_path, detect_focus=False)
    mb_raw = {
        "mode": args.mode,
        "quality": args.quality,
        "occlusion_guard": not bool(getattr(args, "no_occlusion_guard", False)),
    }
    if args.shutter_angle is not None:
        mb_raw["shutter_angle"] = float(args.shutter_angle)
    if args.samples is not None:
        mb_raw["samples"] = int(args.samples)
    mb_cfg = parse_motion_blur_config(mb_raw)

    target_w, target_h = resolve_resolution(args.resolution, meta)
    target_fps = resolve_fps(args.fps, meta)
    if args.preview:
        target_w = max((target_w // 4) * 2, 360)
        target_h = max((target_h // 4) * 2, 360)
        target_fps = min(target_fps, 50)

    if args.output:
        out_path = os.path.abspath(args.output)
    else:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        suffix = "_compare" if args.compare else ""
        out_path = os.path.join(
            DEFAULT_EXPORT_DIR,
            f"{stem}_motionblur_{int(round(mb_cfg['shutter_angle']))}deg{suffix}.mp4",
        )

    enc = resolve_video_encoder(PREFERRED_HW_ENCODER if args.preview else "libx264")
    t0 = time.perf_counter()
    vid_only = out_path + ".mb_vidonly.mp4" if (meta.get("has_audio") and not args.no_audio) else out_path
    _, stats = apply_motion_blur_to_video(
        input_path=in_path,
        output_path=vid_only,
        motion_blur_cfg=mb_cfg,
        target_w=target_w,
        target_h=target_h,
        target_fps=target_fps,
        start_sec=float(args.start_sec or 0.0),
        duration_sec=float(args.duration_sec) if args.duration_sec is not None else None,
        encoder=enc,
        compare_split=bool(args.compare),
    )

    if vid_only != out_path:
        # Remux original audio slice cleanly
        ffmpeg_exe = get_ffmpeg_exe()
        mux_cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", vid_only]
        if args.start_sec and float(args.start_sec) > 0:
            mux_cmd += ["-ss", f"{float(args.start_sec):.3f}"]
        mux_cmd += ["-i", in_path]
        if args.duration_sec is not None and float(args.duration_sec) > 0:
            mux_cmd += ["-t", f"{float(args.duration_sec):.3f}"]
        mux_cmd += [
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-shortest", "-movflags", "+faststart", out_path,
        ]
        try:
            subprocess.run(mux_cmd, check=True, capture_output=True)
        finally:
            if os.path.exists(vid_only):
                try:
                    os.remove(vid_only)
                except OSError:
                    pass

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "status": "ok",
        "output_path": out_path,
        "elapsed_sec": elapsed,
        "fps_throughput": round(stats["frames"] / max(elapsed, 0.01), 2),
        "motion_blur": stats,
    }
    print(json.dumps(summary, indent=2))


def cmd_mask_preview(args):
    """Exports a single-frame composite preview with colored mask seam contours & labels
    so the user can verify 3x clone / split-screen seam placement before rendering."""
    with open(args.timeline, "r", encoding="utf-8-sig") as f:
        tl = resolve_timeline_presets_and_questions(json.load(f))
    clips = tl.get("clips", [])
    clip_idx = int(args.clip_index)
    if clip_idx < 0 or clip_idx >= len(clips):
        raise IndexError(f"clip_index {clip_idx} out of range (timeline has {len(clips)} clips).")
    clip_cfg = clips[clip_idx]
    raw_layers = clip_cfg.get("layers", []) or []
    if not raw_layers:
        raise ValueError(f"Clip {clip_idx} has no 'layers' defined.")

    first_meta = inspect_media(clip_cfg["path"], detect_focus=False)
    target_w, target_h = resolve_resolution(tl.get("resolution", "source"), first_meta)
    target_fps = resolve_fps(tl.get("fps", "source"), first_meta)
    if args.preview:
        target_w = max((target_w // 4) * 2, 360)
        target_h = max((target_h // 4) * 2, 360)

    with tempfile.TemporaryDirectory(prefix="vstudio_maskprev_") as mp_tmp_dir:
        def _grab_frame(src_path, at_sec, fit_mode, focus_xy, crop_scale, tag="base"):
            tmp_path = os.path.join(mp_tmp_dir, f"preview_{tag}.mp4")
            normalize_video_clip(
                src_path,
                tmp_path,
                target_w=target_w,
                target_h=target_h,
                target_fps=target_fps,
                start_sec=at_sec,
                duration_sec=0.25,
                fit_mode=fit_mode,
                focus_xy=focus_xy,
                encoder=resolve_video_encoder(PREFERRED_HW_ENCODER),
                crop_scale=crop_scale,
            )
            cap = cv2.VideoCapture(tmp_path)
            ok, frm = cap.read()
            cap.release()
            if not ok or frm is None:
                raise RuntimeError(f"Failed to grab preview frame from {src_path} at {at_sec}s")
            return frm

        at_offset = max(0.0, float(args.at or 0.0))
        base_fit = clip_cfg.get("fit_mode", "smart_crop")
        base_focus = clip_cfg.get("focus_xy", None)
        base_crop = float(clip_cfg.get("crop_scale", 1.0) or 1.0)
        base_frame = _grab_frame(
            clip_cfg["path"],
            float(clip_cfg.get("start_sec", 0.0)) + at_offset,
            base_fit,
            base_focus,
            base_crop,
            tag="base",
        )

        palette = [(60, 255, 140), (80, 210, 255), (255, 140, 80), (240, 100, 255)]
        comp = base_frame.copy()
        compiled_list = []
        for l_i, lyr in enumerate(raw_layers):
            l_path = lyr.get("path", clip_cfg["path"])
            l_frame = _grab_frame(
                l_path,
                float(lyr.get("start_sec", 0.0)) + at_offset,
                lyr.get("fit_mode", base_fit),
                lyr.get("focus_xy", base_focus),
                float(lyr.get("crop_scale", base_crop) or base_crop),
                tag=f"layer_{l_i}",
            )
            cm = CompiledLayerMask(
                target_w,
                target_h,
                lyr.get("mask"),
                flip_x=bool(lyr.get("flip_x", False)),
                x_offset_pct=float(lyr.get("x_offset_pct", 0.0) or 0.0),
                y_offset_pct=float(lyr.get("y_offset_pct", 0.0) or 0.0),
            )
            cm.composite_onto(
                comp,
                l_frame,
                auto_align=bool(lyr.get("auto_align", False)),
                match_exposure=bool(lyr.get("match_exposure", False)),
            )
            compiled_list.append((l_i + 1, cm))

    annotated = comp.copy()
    for l_num, cm in compiled_list:
        annotated = cm.draw_seam_overlay(annotated, color_bgr=palette[(l_num - 1) % len(palette)], layer_index=l_num)

    # Save clean + seam-annotated side-by-side JPEG in exports/
    out_path = os.path.abspath(
        args.output or os.path.join(QC_SCRATCH_DIR, f"{os.path.splitext(os.path.basename(args.timeline))[0]}_mask_preview.jpg")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Scale down slightly if huge so side-by-side preview is crisp and lightweight
    max_h = 1080
    if comp.shape[0] > max_h:
        s = max_h / float(comp.shape[0])
        pw, ph = int(round(comp.shape[1] * s)), max_h
        c_small = cv2.resize(comp, (pw, ph), interpolation=cv2.INTER_AREA)
        a_small = cv2.resize(annotated, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        c_small, a_small = comp, annotated
    sheet = np.hstack([c_small, a_small])
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(json.dumps({
        "status": "ok",
        "preview_path": out_path,
        "resolution": f"{target_w}x{target_h}",
        "layers_composited": len(compiled_list),
        "at_offset_sec": at_offset,
    }, indent=2))


def cmd_reframe(args):
    """One-shot Dynamic Auto-Reframe (YuNet face tracking + L1 optimal-path smoothing)."""
    in_path = os.path.abspath(args.input)
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Input video not found: {in_path}")
    meta = inspect_media(in_path, detect_focus=False)
    target_w, target_h = resolve_resolution(args.resolution, meta)
    if args.preview:
        target_w = max((target_w // 2) & ~1, 256)
        target_h = max((target_h // 2) & ~1, 256)
    target_fps = resolve_fps(args.fps, meta)
    stem = os.path.splitext(os.path.basename(in_path))[0]
    suffix = "_reframe_compare.mp4" if args.compare else f"_reframe_{args.mode}.mp4"
    out_path = os.path.abspath(args.output or os.path.join(DEFAULT_EXPORT_DIR, f"{stem}{suffix}"))

    res = reframe_and_normalize_clip(
        in_path,
        out_path,
        target_w=target_w,
        target_h=target_h,
        target_fps=target_fps,
        start_sec=float(args.start_sec or 0.0),
        duration_sec=args.duration_sec,
        crop_scale=float(args.crop_scale or 1.0),
        reframe_cfg=args.mode,
        compare_side_by_side=bool(args.compare),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_match_look(args):
    from look_matcher import build_golden_look
    fx, fy = 0.50, 0.44
    if args.focus_xy:
        parts = [float(p.strip()) for p in str(args.focus_xy).split(",")]
        if len(parts) != 2:
            raise ValueError(f"--focus-xy must be 'x,y' (got {args.focus_xy!r})")
        fx, fy = parts[0], parts[1]
    out_cube = args.output or os.path.join(MODEL_CACHE_DIR, "luts", "golden_look.cube")
    compare_jpg = args.compare_jpg or os.path.join(QC_SCRATCH_DIR, os.path.splitext(os.path.basename(out_cube))[0] + "_compare.jpg")
    res = build_golden_look(
        source_path=args.source,
        reference_path=args.reference,
        output_cube_path=out_cube,
        source_sec=args.source_sec,
        ref_sec=args.ref_sec,
        crop_scale=args.crop_scale,
        focus_xy=(fx, fy),
        compare_jpg_path=compare_jpg,
        title=args.title or os.path.splitext(os.path.basename(out_cube))[0],
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_export_otio(args):
    """Exports a studio timeline JSON to a valid OpenTimelineIO (.otio) file for DaVinci Resolve / Premiere Pro."""
    if not os.path.exists(args.timeline):
        raise FileNotFoundError(f"Timeline JSON not found: {args.timeline}")
    with open(args.timeline, "r", encoding="utf-8") as f:
        raw_tl = json.load(f)
    tl = resolve_timeline_presets_and_questions(raw_tl)
    fps = float(tl.get("fps", 25) or 25)
    stem = os.path.splitext(os.path.basename(args.timeline))[0]
    out_path = args.output or os.path.join(QC_SCRATCH_DIR, f"{stem}.otio")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    def _rt(sec):
        return {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": round(float(sec) * fps, 4)}

    def _tr(start_sec, dur_sec):
        return {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(start_sec), "duration": _rt(dur_sec)}

    def _path_to_uri(p):
        if not p:
            return ""
        from pathlib import Path
        return Path(os.path.abspath(p)).as_uri()

    v_children = []
    for idx, c in enumerate(tl.get("clips") or []):
        src = str(c.get("path") or "")
        start_s = float(c.get("start_sec", 0.0) or 0.0)
        dur_s = c.get("duration_sec")
        if dur_s is None and src and os.path.exists(src):
            dur_s = max(0.04, float(inspect_media(src, detect_focus=False).get("duration_sec") or 1.0) - start_s)
        dur_s = float(dur_s or 1.0)
        spd = float(c.get("speed", 1.0) or 1.0)
        effects = []
        if abs(spd - 1.0) > 1e-3:
            effects.append({"OTIO_SCHEMA": "LinearTimeWarp.1", "name": "Speed", "effect_name": "LinearTimeWarp", "time_scalar": spd})
        v_children.append({
            "OTIO_SCHEMA": "Clip.2",
            "name": os.path.basename(src) or f"Clip_{idx + 1}",
            "media_reference": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "target_url": _path_to_uri(src),
            },
            "source_range": _tr(start_s, dur_s),
            "effects": effects,
            "metadata": {
                "local_ai_video_studio": {
                    "crop_scale": c.get("crop_scale", 1.0),
                    "focus_xy": c.get("focus_xy", "auto"),
                }
            },
        })

    markers = []
    for sub in (tl.get("subtitles") or []):
        t0 = float(sub.get("start_sec", 0.0) or 0.0)
        t1 = float(sub.get("end_sec", t0 + 0.5) or (t0 + 0.5))
        markers.append({
            "OTIO_SCHEMA": "Marker.2",
            "name": str(sub.get("text") or "")[:80],
            "color": "CYAN",
            "marked_range": _tr(t0, max(0.04, t1 - t0)),
        })

    tracks = [
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "V1_Main",
            "kind": "Video",
            "children": v_children,
            "markers": markers,
        }
    ]
    broll_items = list(tl.get("b_roll") or []) + list(tl.get("video_overlays") or [])
    if broll_items:
        # Pack B-roll onto non-overlapping V2_BRoll / V3_BRoll... tracks to preserve exact timeline timing
        b_tracks = []
        for b_idx, br in enumerate(sorted(broll_items, key=lambda x: float(x.get("start_sec", 0.0) or 0.0))):
            bs = float(br.get("start_sec", 0.0) or 0.0)
            be = float(br.get("end_sec", bs + 1.0) or (bs + 1.0))
            b_dur = max(0.04, be - bs)
            b_spd = float(br.get("speed", 1.0) or 1.0)
            b_effects = []
            if abs(b_spd - 1.0) > 1e-3:
                b_effects.append({"OTIO_SCHEMA": "LinearTimeWarp.1", "name": "Speed", "effect_name": "LinearTimeWarp", "time_scalar": b_spd})
            placed = False
            for tr_state in b_tracks:
                if bs >= tr_state["cursor"] - 1e-3:
                    if bs > tr_state["cursor"] + 0.01:
                        tr_state["children"].append({"OTIO_SCHEMA": "Gap.1", "source_range": _tr(0.0, bs - tr_state["cursor"])})
                    b_src = str(br.get("path") or "")
                    tr_state["children"].append({
                        "OTIO_SCHEMA": "Clip.2",
                        "name": os.path.basename(b_src) or f"BRoll_{b_idx + 1}",
                        "media_reference": {"OTIO_SCHEMA": "ExternalReference.1", "target_url": _path_to_uri(b_src)},
                        "source_range": _tr(float(br.get("source_start_sec", 0.0) or 0.0), b_dur * max(b_spd, 0.1)),
                        "effects": b_effects,
                    })
                    tr_state["cursor"] = be
                    placed = True
                    break
            if not placed:
                children = []
                if bs > 0.01:
                    children.append({"OTIO_SCHEMA": "Gap.1", "source_range": _tr(0.0, bs)})
                b_src = str(br.get("path") or "")
                children.append({
                    "OTIO_SCHEMA": "Clip.2",
                    "name": os.path.basename(b_src) or f"BRoll_{b_idx + 1}",
                    "media_reference": {"OTIO_SCHEMA": "ExternalReference.1", "target_url": _path_to_uri(b_src)},
                    "source_range": _tr(float(br.get("source_start_sec", 0.0) or 0.0), b_dur * max(b_spd, 0.1)),
                    "effects": b_effects,
                })
                b_tracks.append({"cursor": be, "children": children})
        for t_i, tr_state in enumerate(b_tracks):
            tracks.append({"OTIO_SCHEMA": "Track.1", "name": f"V{t_i + 2}_BRoll", "kind": "Video", "children": tr_state["children"]})

    otio_doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": stem,
        "global_start_time": _rt(0.0),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
        },
        "metadata": {
            "local_ai_video_studio": {
                "preset": tl.get("_resolved_preset") or tl.get("preset"),
                "resolution": tl.get("resolution", "9:16"),
                "fps": fps,
            }
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(otio_doc, f, indent=2, ensure_ascii=False)
    print(json.dumps({
        "status": "ok",
        "output_otio": os.path.abspath(out_path),
        "clips": len(v_children),
        "b_roll": len(broll_items),
        "markers": len(markers),
    }, indent=2))


def cmd_reel(args):
    """1-command end-to-end Instagram Reel pipeline:
    analyze (--visual) -> auto-draft -> check -> storyboard -> render (instagram_max) + optional brand cover."""
    src_path = os.path.abspath(args.input)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Input clip not found: {src_path}")
    stem = os.path.splitext(os.path.basename(src_path))[0] or "reel"
    os.makedirs("projects", exist_ok=True)
    os.makedirs(QC_SCRATCH_DIR, exist_ok=True)

    an_path = os.path.abspath(os.path.join("projects", f"{stem}_analysis.json"))
    tl_path = os.path.abspath(args.timeline or os.path.join("projects", f"{stem}_reel.json"))
    sb_path = os.path.abspath(os.path.join(QC_SCRATCH_DIR, f"{stem}_storyboard.jpg"))

    # 1. Analyze (inspect + silence + optional Whisper + visual index)
    meta = inspect_media(src_path, detect_focus=True)
    silences = []
    cues = []
    if meta.get("has_audio") and meta.get("media_type") == "video":
        silences = detect_audio_silences(src_path, noise_db=-34.0, min_silence_sec=0.45)
        if not bool(getattr(args, "no_transcribe", False)):
            tr = transcribe_media_ro(
                src_path,
                language=getattr(args, "language", "ro") or "ro",
                model_size=getattr(args, "model", "large-v3-turbo") or "large-v3-turbo",
                max_words_per_cue=4,
                max_chars_per_cue=28,
                max_lines=1,
            )
            cues = tr.get("cues", [])
            try:
                from audio_engine import unload_whisper_models
                unload_whisper_models()
            except Exception:
                pass

    vis_sheet = os.path.join(QC_SCRATCH_DIR, f"{stem}_visual_index.jpg")
    visual_info = build_visual_clip_index(src_path, vis_sheet, num_samples=12)
    an_doc = {
        "status": "ok",
        "media": meta,
        "silences": silences,
        "cue_count": len(cues),
        "cues": cues,
        "visual": visual_info,
    }
    with open(an_path, "w", encoding="utf-8") as f:
        json.dump(an_doc, f, indent=2, ensure_ascii=False)

    # 2. Auto-Draft
    focus_xy = (visual_info or {}).get("recommended_focus_xy") or meta.get("auto_focus_xy")
    timeline, draft_summary = build_auto_draft_timeline(
        source_path=src_path,
        duration_sec=float(meta.get("duration_sec") or 0.0),
        silences=silences,
        cues=cues,
        preset=getattr(args, "preset", "alexandra_golden_slate") or "alexandra_golden_slate",
        auto_cut=not bool(getattr(args, "no_auto_cut", False)),
        alternate_crops=True,
        focus_xy=focus_xy,
        detect_retakes=True,
        drop_retakes=bool(getattr(args, "drop_retakes", False)),
        detect_bloopers=True,
        drop_bloopers=bool(getattr(args, "drop_bloopers", False)),
    )
    with open(tl_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    # 3. Pre-Flight Check
    ck_report = check_timeline(timeline, resolve_fn=resolve_timeline_presets_and_questions, strict=False)
    stop_at = str(getattr(args, "stop_at", "render") or "render").strip().lower()
    if stop_at == "draft":
        print(json.dumps({
            "status": "ok",
            "stopped_at": "draft",
            "analysis_path": an_path.replace("\\", "/"),
            "timeline_path": tl_path.replace("\\", "/"),
            "check_passed": ck_report.get("passed"),
            "draft": draft_summary,
        }, indent=2, ensure_ascii=False))
        return

    # 4. Storyboard
    sb_res = render_timeline_storyboard(
        timeline,
        sb_path,
        num_frames=8,
        resolve_fn=resolve_timeline_presets_and_questions,
        resolve_res_fn=resolve_resolution,
    )
    if stop_at == "storyboard":
        print(json.dumps({
            "status": "ok",
            "stopped_at": "storyboard",
            "analysis_path": an_path.replace("\\", "/"),
            "timeline_path": tl_path.replace("\\", "/"),
            "storyboard_path": sb_res.get("storyboard_path"),
            "best_cover_timestamps": (visual_info or {}).get("best_cover_timestamps", []),
            "check_passed": ck_report.get("passed"),
            "clip_count": len(timeline.get("clips") or []),
            "subtitle_count": len(timeline.get("subtitles") or []),
        }, indent=2, ensure_ascii=False))
        return

    # 5. Render (defaults to instagram_max for Reels!)
    ren_args = argparse.Namespace(
        timeline=tl_path,
        output=getattr(args, "output", None),
        preview=bool(getattr(args, "preview", False)),
        cover=bool(getattr(args, "cover", False)),
        cover_top_text=getattr(args, "cover_top_text", None),
        cover_bottom_lines=getattr(args, "cover_bottom_lines", None),
        cover_timestamp=getattr(args, "cover_timestamp", None),
        around=None,
        window=2.5,
        quality_profile=getattr(args, "quality_profile", "instagram_max") or "instagram_max",
        full=False,
        verbose=False,
        no_fast_path=bool(getattr(args, "no_fast_path", False)),
    )
    cmd_render(ren_args)


def build_parser():
    p = argparse.ArgumentParser(
        prog="video_studio_cli",
        description=f"Universal Local AI Video Studio CLI ({PLATFORM_NAME} | {HW_ENCODER_LABEL})",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check local video studio dependencies, FFmpeg, OS hardware preview, and presets")
    p_doc.add_argument("--output", "-o", help="Optional path to save doctor JSON report")
    p_doc.set_defaults(func=cmd_doctor)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect one or more video files via FFmpeg")
    p_ins.add_argument("--inputs", "-i", nargs="+", required=True, help="Input video file paths")
    p_ins.add_argument("--output", "-o", help="Optional path to save metadata JSON")
    p_ins.set_defaults(func=cmd_inspect)

    # analyze (all-in-one token-lean inspect + silencedetect + Romanian 1-line transcription)
    p_an = sub.add_parser("analyze", help="One-shot local inspect + silence detection + compact Romanian transcription")
    p_an.add_argument("--input", "-i", required=True, help="Input Sony/video file")
    p_an.add_argument("--language", "-l", default="ro", help="Language code ('ro', 'en', 'auto')")
    p_an.add_argument("--model", "-m", default="large-v3-turbo", choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], help="Whisper model size")
    p_an.add_argument("--max-words", type=int, default=4, help="Max words per subtitle cue (default 4 for 1-line Reels)")
    p_an.add_argument("--max-chars", type=int, default=28, help="Max characters per subtitle cue (default 28)")
    p_an.add_argument("--max-lines", type=int, default=1, help="Max lines tag per spoken cue (default 1)")
    p_an.add_argument("--silence-db", type=float, default=-34.0, help="FFmpeg silencedetect threshold in dB (default -34)")
    p_an.add_argument("--min-silence", type=float, default=0.85, help="Minimum silence gap in seconds (default 0.85)")
    p_an.add_argument("--no-transcribe", action="store_true", help="Skip Whisper transcription (for silent B-roll)")
    p_an.add_argument("--visual", action="store_true", help="Generate a low-RAM visual contact sheet + scene/focus/cover recommendations")
    p_an.add_argument("--samples", type=int, default=12, help="Number of keyframes to sample for --visual (default 12, max 24)")
    p_an.add_argument("--visual-out", default=None, help="Optional output path for the visual index JPEG")
    p_an.add_argument("--max-clips", type=int, default=32, help="Max video clips to index when --input is a folder (default 32)")
    p_an.add_argument("--output", "-o", default=None, help="Optional path to save full analysis JSON")
    p_an.add_argument("--srt", default=None, help="Optional path to save .srt")
    p_an.set_defaults(func=cmd_analyze)

    # draft (local auto-rough-cut + crop alternation + retake detection + ripple subtitle remapping)
    p_dr = sub.add_parser("draft", help="Auto-generate a ready-to-render rough-cut timeline JSON locally (cuts silences, alternates 4K crops, remaps subtitles)")
    p_dr.add_argument("--input", "-i", default=None, help="Input video file (.MP4/.MOV)")
    p_dr.add_argument("--analysis", "-a", default=None, help="Existing `analyze` JSON (instant, skips re-running Whisper/FFmpeg)")
    p_dr.add_argument("--preset", "-p", default="alexandra_golden_slate", help="Studio preset name (default 'alexandra_golden_slate', or 'none')")
    p_dr.add_argument("--output", "-o", default=None, help="Output timeline JSON path (default projects/<stem>_draft.json)")
    p_dr.add_argument("--no-auto-cut", action="store_true", help="Keep full source duration without auto-cutting silences")
    p_dr.add_argument("--no-alternate-crops", action="store_true", help="Keep crop_scale=1.0 on all clips")
    p_dr.add_argument("--crop-cycle", default="1.0,1.16,1.28,1.16", help="Comma-separated lossless 4K crop scales to alternate across cuts")
    p_dr.add_argument("--min-pause", type=float, default=0.90, help="Minimum internal silence gap in seconds to cut (default 0.90)")
    p_dr.add_argument("--pad", type=float, default=0.18, help="Speech breath padding in seconds around cuts (default 0.18)")
    p_dr.add_argument("--cut-ranges", default=None, help="Extra source ranges to cut out, e.g. '0.0-3.5,14.0-19.2'")
    p_dr.add_argument("--drop-retakes", action="store_true", help="Automatically drop earlier false-start retake segments")
    p_dr.add_argument("--drop-bloopers", action="store_true", help="Automatically drop detected Romanian/English setup/wrap-up blooper chatter segments")
    p_dr.add_argument("--silence-db", type=float, default=-34.0, help="FFmpeg silencedetect threshold in dB (when using --input)")
    p_dr.add_argument("--language", "-l", default="ro", help="Language code for Whisper (when using --input)")
    p_dr.add_argument("--model", "-m", default="large-v3-turbo", choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], help="Whisper model size")
    p_dr.add_argument("--max-words", type=int, default=4, help="Max words per subtitle cue (default 4)")
    p_dr.add_argument("--max-chars", type=int, default=28, help="Max chars per subtitle cue (default 28)")
    p_dr.add_argument("--max-lines", type=int, default=1, help="Max lines per subtitle cue (default 1)")
    p_dr.add_argument("--no-transcribe", action="store_true", help="Skip Whisper transcription (for silent B-roll)")
    p_dr.set_defaults(func=cmd_draft)

    # check (zero-cost pre-flight linter & text storyboard)
    p_ck = sub.add_parser("check", help="Validate a timeline JSON in <50ms (typos, missing files, bounds, storyboard) without rendering")
    p_ck.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_ck.add_argument("--strict", action="store_true", help="Exit with code 2 if any validation error or warning is found")
    p_ck.set_defaults(func=cmd_check)

    # storyboard (instant ~1-2s visual pre-render preview sheet without encoding MP4)
    p_sb = sub.add_parser("storyboard", help="Render 8-12 WYSIWYG proxy keyframes directly from a timeline JSON in ~1-2s (no MP4 encode)")
    p_sb.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_sb.add_argument("--frames", "-n", type=int, default=8, help="Number of keyframes to render (default 8, max 16)")
    p_sb.add_argument("--output", "-o", default=None, help="Optional output JPEG path (defaults to exports/<name>_storyboard.jpg)")
    p_sb.set_defaults(func=cmd_storyboard)

    # edit (atomic natural-language-friendly timeline mutations — zero full-JSON rewrites)
    p_ed = sub.add_parser("edit", help="Apply an atomic edit to a timeline JSON (add-picture, add-bw-fade, add-question, cut-range, color, audio)")
    ed_sub = p_ed.add_subparsers(dest="edit_action", required=True)

    p_ep = ed_sub.add_parser("add-picture", help="Add a floating picture overlay to pictures[]")
    p_ep.add_argument("--timeline", "-t", required=True)
    p_ep.add_argument("--path", "-p", required=True, help="Image file path (.jpg/.png/.webp)")
    p_ep.add_argument("--start", type=float, required=True, help="Start time in seconds")
    p_ep.add_argument("--end", type=float, required=True, help="End time in seconds")
    p_ep.add_argument("--layout", default=None, choices=sorted(PICTURE_LAYOUT_PRESETS.keys()))
    p_ep.add_argument("--x-pct", type=float, default=None)
    p_ep.add_argument("--y-pct", type=float, default=None)
    p_ep.add_argument("--width-pct", type=float, default=None)
    p_ep.add_argument("--max-height-pct", type=float, default=None)
    p_ep.add_argument("--caption", default=None)
    p_ep.add_argument("--animation", default=None, choices=["pop_in", "fade", "slide_down", "drop_from_top", "slide_up", "slide_left", "slide_right", "zoom_in"])
    p_ep.add_argument("--frame-style", default=None, choices=["card", "clean", "border", "polaroid", "glass"])
    p_ep.add_argument("--tilt", type=float, default=None)
    p_ep.add_argument("--dim-background", type=float, default=None)
    p_ep.add_argument("--ken-burns", default=None, help="'in', 'out', or float e.g. 0.06")
    p_ep.add_argument("--z-order", default=None, choices=["below_subtitles", "above_subtitles"])
    p_ep.set_defaults(func=cmd_edit)

    p_ebr = ed_sub.add_parser("add-broll", help="Add a moving video B-roll overlay to b_roll[] (keeps A-roll dialogue uninterrupted)")
    p_ebr.add_argument("--timeline", "-t", required=True)
    p_ebr.add_argument("--path", "-p", required=True, help="B-roll video file path (.mp4/.mov)")
    p_ebr.add_argument("--start", type=float, required=True, help="Start time on timeline (sec)")
    p_ebr.add_argument("--end", type=float, required=True, help="End time on timeline (sec)")
    p_ebr.add_argument("--source-start", type=float, default=0.0, help="Trim in-point inside B-roll clip (sec)")
    p_ebr.add_argument("--speed", type=float, default=1.0, help="Playback speed (default 1.0)")
    p_ebr.add_argument("--layout", default="fullscreen", choices=list(BROLL_LAYOUTS))
    p_ebr.add_argument("--fit-mode", default="smart_crop", choices=["smart_crop", "contain"])
    p_ebr.add_argument("--fade-in", type=float, default=0.20)
    p_ebr.add_argument("--fade-out", type=float, default=0.20)
    p_ebr.add_argument("--volume", type=float, default=0.0, help="B-roll ambient volume (default 0.0 muted)")
    p_ebr.add_argument("--z-order", default="below_subtitles", choices=["below_subtitles", "above_subtitles"])
    p_ebr.set_defaults(func=cmd_edit)

    p_eb = ed_sub.add_parser("add-bw-fade", help="Add a timed B&W color fade or intro/outro B&W fade")
    p_eb.add_argument("--timeline", "-t", required=True)
    p_eb.add_argument("--start", type=float, default=None)
    p_eb.add_argument("--end", type=float, default=None)
    p_eb.add_argument("--mode", default="to_bw_and_back", choices=["color_to_bw", "bw_to_color", "to_bw_and_back", "full"])
    p_eb.add_argument("--style", default="cinema", choices=list(BW_STYLES))
    p_eb.add_argument("--fade-in", type=float, default=None)
    p_eb.add_argument("--fade-out", type=float, default=None)
    p_eb.add_argument("--intensity", type=float, default=1.0)
    p_eb.add_argument("--contrast", type=float, default=None)
    p_eb.add_argument("--vignette", type=float, default=None)
    p_eb.add_argument("--hold-after", action="store_true")
    p_eb.add_argument("--no-hold-after", action="store_true")
    p_eb.add_argument("--after-subtitles", action="store_true")
    p_eb.add_argument("--intro", type=float, default=None, help="Set top-level bw_fade_in_sec")
    p_eb.add_argument("--outro", type=float, default=None, help="Set top-level bw_fade_out_sec")
    p_eb.set_defaults(func=cmd_edit)

    p_eq = ed_sub.add_parser("add-question", help="Add an on-screen typewriter question + voice mute + keyboard SFX")
    p_eq.add_argument("--timeline", "-t", required=True)
    p_eq.add_argument("--start", type=float, required=True)
    p_eq.add_argument("--end", type=float, required=True)
    p_eq.add_argument("--text", required=True)
    p_eq.add_argument("--y-pct", type=float, default=None)
    p_eq.add_argument("--font", default=None)
    p_eq.add_argument("--size", type=int, default=None)
    p_eq.set_defaults(func=cmd_edit)

    p_ec = ed_sub.add_parser("cut-range", help="Ripple-cut a timeline range [start, end] and shift all downstream overlays/subtitles")
    p_ec.add_argument("--timeline", "-t", required=True)
    p_ec.add_argument("--start", type=float, required=True)
    p_ec.add_argument("--end", type=float, required=True)
    p_ec.set_defaults(func=cmd_edit)

    p_ecp = ed_sub.add_parser("cut-phrase", help="Transcript-native ripple cut: remove spoken phrase by quoting its words")
    p_ecp.add_argument("--timeline", "-t", required=True)
    p_ecp.add_argument("--phrase", required=True, help="Spoken words to cut (diacritic-insensitive Romanian/English)")
    p_ecp.add_argument("--pad", type=float, default=0.05, help="Optional trim padding in seconds (default 0.05)")
    p_ecp.set_defaults(func=cmd_edit)

    p_ezp = ed_sub.add_parser("zoom-phrase", help="Transcript-native punch-in zoom synced to a spoken phrase")
    p_ezp.add_argument("--timeline", "-t", required=True)
    p_ezp.add_argument("--phrase", required=True, help="Spoken words to emphasize with a punch-in zoom")
    p_ezp.add_argument("--scale", type=float, default=1.28, help="Zoom scale factor (default 1.28)")
    p_ezp.add_argument("--mode", default="smooth", choices=["smooth", "cut"])
    p_ezp.set_defaults(func=cmd_edit)

    p_ebp = ed_sub.add_parser("broll-phrase", help="Transcript-native B-roll overlay synced to a spoken phrase")
    p_ebp.add_argument("--timeline", "-t", required=True)
    p_ebp.add_argument("--phrase", required=True, help="Spoken words to cover with moving B-roll")
    p_ebp.add_argument("--path", "-p", required=True, help="B-roll video file path (.mp4/.mov)")
    p_ebp.add_argument("--layout", default="fullscreen", choices=list(BROLL_LAYOUTS))
    p_ebp.add_argument("--source-start", type=float, default=0.0)
    p_ebp.add_argument("--speed", type=float, default=1.0)
    p_ebp.add_argument("--volume", type=float, default=0.0)
    p_ebp.add_argument("--fade-in", type=float, default=0.20)
    p_ebp.add_argument("--fade-out", type=float, default=0.20)
    p_ebp.set_defaults(func=cmd_edit)

    p_ehp = ed_sub.add_parser("hook-phrase", help="Transcript-native viral hook: copy a spoken phrase to t=0.0 and shift timeline")
    p_ehp.add_argument("--timeline", "-t", required=True)
    p_ehp.add_argument("--phrase", required=True, help="Punchy spoken hook to copy to the start of the video")
    p_ehp.add_argument("--pad", type=float, default=0.12)
    p_ehp.add_argument("--transition", default="dip_to_black", help="Transition from hook into main video (default dip_to_black)")
    p_ehp.set_defaults(func=cmd_edit)

    p_ecl = ed_sub.add_parser("color", help="Update global or per-clip color_adjust sliders or apply a quick mood preset")
    p_ecl.add_argument("--timeline", "-t", required=True)
    p_ecl.add_argument("--set", nargs="*", default=None, help="Key=value pairs, e.g. temperature=-12 contrast=10 bloom=14")
    p_ecl.add_argument("--quick-preset", default=None, choices=sorted(COLOR_QUICK_PRESETS.keys()))
    p_ecl.add_argument("--clip", type=int, default=None, help="Optional clip index for per-clip override")
    p_ecl.add_argument("--reset", action="store_true", help="Clear color_adjust overrides")
    p_ecl.set_defaults(func=cmd_edit)

    p_erf = ed_sub.add_parser("reframe", help="Enable/disable dynamic YuNet auto_reframe globally or per clip")
    p_erf.add_argument("--timeline", "-t", required=True)
    p_erf.add_argument("--mode", "-m", default="track_face", choices=["track_face", "gentle", "dynamic", "off"])
    p_erf.add_argument("--clip", type=int, default=None, help="Optional clip index for per-clip override")
    p_erf.add_argument("--stride", type=int, default=None, help="Optional detection stride (1..15)")
    p_erf.set_defaults(func=cmd_edit)

    p_eclp = ed_sub.add_parser("clip", help="Update per-clip j_cut_sec, l_cut_sec, crop_scale, speed, or transition")
    p_eclp.add_argument("--timeline", "-t", required=True)
    p_eclp.add_argument("--index", "-i", type=int, required=True, help="0-based clip index in clips[]")
    p_eclp.add_argument("--j-cut", type=float, default=None, help="Lead-in audio overlap in seconds (e.g. 0.30)")
    p_eclp.add_argument("--l-cut", type=float, default=None, help="Trail-out audio overlap in seconds (e.g. 0.30)")
    p_eclp.add_argument("--crop-scale", type=float, default=None, help="Lossless 4K focal crop scale (>= 1.0)")
    p_eclp.add_argument("--speed", type=float, default=None, help="Clip playback speed multiplier")
    p_eclp.add_argument("--transition", default=None, help="Transition type (or 'none' for hard cut)")
    p_eclp.add_argument("--transition-dur", type=float, default=None, help="Transition duration in seconds")
    p_eclp.set_defaults(func=cmd_edit)

    p_ea = ed_sub.add_parser("audio", help="Update voice_enhance, loudnorm, or background music")
    p_ea.add_argument("--timeline", "-t", required=True)
    p_ea.add_argument("--voice", default=None, help="'ai_studio', 'voice_isolation', 'dji_studio', 'subtle', or 'false'")
    p_ea.add_argument("--loudnorm", default=None, help="'true' or 'false'")
    p_ea.add_argument("--music", default=None, help="Path to background music file")
    p_ea.add_argument("--music-volume", type=float, default=None)
    p_ea.add_argument("--duck", default=None, help="'true' or 'false'")
    p_ea.set_defaults(func=cmd_edit)

    p_ebat = ed_sub.add_parser("batch", help="Apply a JSON list of {action, ...} edits atomically in one process")
    p_ebat.add_argument("--timeline", "-t", required=True)
    p_ebat.add_argument("--ops", required=True, help="JSON array string, path to .json file, or '-' for stdin")
    p_ebat.set_defaults(func=cmd_edit)

    # schema (universal ~350-token self-describing cheat sheet for any LLM)
    p_sc = sub.add_parser("schema", help="Print a compact self-describing cheat sheet of all commands, presets, transitions, and options for any LLM")
    p_sc.add_argument("--text", action="store_true", help="Output ultra-compact plain text instead of JSON")
    p_sc.set_defaults(func=cmd_schema)

    # transcribe
    p_tr = sub.add_parser("transcribe", help="Transcribe Romanian speech from video or Timeline JSON into subtitles & .srt")
    p_tr.add_argument("--input", "-i", required=True, help="Input video file (.mov/.mp4) or Timeline JSON (.json)")
    p_tr.add_argument("--language", "-l", default="ro", help="Language code ('ro', 'en', 'auto')")
    p_tr.add_argument("--model", "-m", default="large-v3-turbo", choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], help="Whisper model size")
    p_tr.add_argument("--style", "-s", default="clean_minimal", choices=SUBTITLE_STYLES, help="Subtitle visual style")
    p_tr.add_argument("--max-words", type=int, default=4, help="Max words per cue (default 4)")
    p_tr.add_argument("--max-chars", type=int, default=28, help="Max chars per cue (default 28)")
    p_tr.add_argument("--max-lines", type=int, default=1, help="Max lines per cue (default 1)")
    p_tr.add_argument("--full", action="store_true", help="Include full per-word timestamps in stdout JSON")
    p_tr.add_argument("--output", "-o", default=None, help="Optional output JSON path")
    p_tr.add_argument("--srt", default=None, help="Optional output .srt path")
    p_tr.set_defaults(func=cmd_transcribe)

    # render
    p_ren = sub.add_parser("render", help="Render a full timeline JSON project (or fast slice via --around) with auto-validation")
    p_ren.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_ren.add_argument("--output", "-o", default=None, help=f"Output .mp4 path (defaults to {DEFAULT_EXPORT_DIR}/<timeline_name>.mp4)")
    p_ren.add_argument("--preview", action="store_true", help="Fast proxy preview render (50%% resolution, max 30fps)")
    p_ren.add_argument("--cover", action="store_true", help="Also export an Instagram cover thumbnail (_cover.jpg)")
    p_ren.add_argument("--cover-top-text", default=None, help="Alexandra brand cover: tilted +3 deg black top banner text")
    p_ren.add_argument("--cover-bottom-lines", nargs="+", default=None, help="Alexandra brand cover: deep green bottom banner lines (1-2 lines)")
    p_ren.add_argument("--cover-timestamp", type=float, default=None, help="Optional frame timestamp (sec) for cover export")
    p_ren.add_argument("--no-fast-path", action="store_true", help="Disable pure-FFmpeg 10-bit fast path and force Python FX pipeline")
    p_ren.add_argument("--around", type=float, default=None, help="Fast slice render centered at timestamp in seconds (e.g. --around 8.0)")
    p_ren.add_argument("--window", type=float, default=2.5, help="Total slice window duration in seconds when --around is set (default 2.5)")
    p_ren.add_argument("--verbose", action="store_true", help="Print full verbose telemetry & validation JSON to stdout (saved to exports/<name>_render_report.json either way)")
    p_ren.add_argument(
        "--quality-profile",
        default=None,
        choices=list(EXPORT_QUALITY_PROFILES.keys()),
        help="Override export quality profile: 'master_max' (default, CRF 15 slow max 80M AAC 320k) or 'instagram_max' (CRF 17 medium max 18M AAC 192k)",
    )
    p_ren.set_defaults(func=cmd_render)

    # validate
    p_val = sub.add_parser("validate", help="Generate visual contact sheet & quality report for a rendered video")
    p_val.add_argument("--video", "-v", required=True, help="Path to rendered .mp4 file")
    p_val.add_argument("--output", "-o", default=None, help="Optional path to validation report .json (defaults to exports/)")
    p_val.set_defaults(func=cmd_validate)

    # inspect-window
    p_iw = sub.add_parser("inspect-window", help="Extract an annotated frame strip around a specific timestamp (e.g. second 8 or 15)")
    p_iw.add_argument("--video", "-v", required=True, help="Path to MP4 video file")
    p_iw.add_argument("--at", type=float, required=True, help="Target timestamp in seconds")
    p_iw.add_argument("--span", type=float, default=1.6, help="Total time span around --at in seconds (default 1.6)")
    p_iw.add_argument("--frames", "-n", type=int, default=8, help="Number of frames to sample across span (default 8)")
    p_iw.add_argument("--output", "-o", default=None, help="Optional output JPEG strip path")
    p_iw.set_defaults(func=cmd_inspect_window)

    # patch-at
    p_pa = sub.add_parser("patch-at", help="Modify a transition, Romanian subtitle, effect, or duration at a specific second (e.g. --at 8.0)")
    p_pa.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_pa.add_argument("--at", type=float, required=True, help="Target timestamp in seconds")
    p_pa.add_argument("--transition", default=None, help="New transition type at nearest seam")
    p_pa.add_argument("--transition-duration", type=float, default=None, help="New transition duration in seconds")
    p_pa.add_argument("--subtitle", default=None, help="New Romanian subtitle text for the cue/clip at --at")
    p_pa.add_argument("--effect", default=None, help="New motion effect for the clip at --at")
    p_pa.add_argument("--fit-mode", default=None, choices=["smart_crop", "blur_pad", "contain"], help="New fit mode for the clip at --at")
    p_pa.add_argument("--clip-duration", type=float, default=None, help="New duration in seconds for the clip at --at")
    p_pa.add_argument("--title", default=None, help="New title overlay text for the clip at --at")
    p_pa.add_argument("--title-subtitle", default=None, help="New title overlay subtitle for the clip at --at")
    p_pa.add_argument("--render-slice", default=None, help="Optional output .mp4 path to immediately render a 2.5s preview slice around --at")
    p_pa.add_argument("--window", type=float, default=2.5, help="Slice window duration when --render-slice is used (default 2.5)")
    p_pa.set_defaults(func=cmd_patch_at)

    # stabilize
    p_st = sub.add_parser("stabilize", help="Cinema L1 Optimal-Path optical stabilization for a single video clip")
    p_st.add_argument("--input", "-i", required=True, help="Input video file (.MP4/.MOV)")
    p_st.add_argument("--output", "-o", default=None, help=f"Output .mp4 path (defaults to {DEFAULT_EXPORT_DIR}/<stem>_stabilized_<mode>_<crop>.mp4)")
    p_st.add_argument("--mode", "-m", default="cinema", choices=sorted(STABILIZE_MODES.keys()), help="Stabilization profile: cinema (default fluid-head pan), gentle, strong, tripod (lock-down)")
    p_st.add_argument("--crop-scale", type=float, default=None, help="Crop zoom budget (e.g. 1.10 for 10%% crop; defaults to mode preset)")
    p_st.add_argument("--resolution", default="source", help="Output resolution preset ('source', '4k', '16:9', '9:16', etc.)")
    p_st.add_argument("--fps", default="source", help="Output FPS ('source', '25', '50', '30')")
    p_st.add_argument("--start-sec", type=float, default=0.0, help="Optional trim in-point (seconds)")
    p_st.add_argument("--duration-sec", type=float, default=None, help="Optional trim duration (seconds)")
    p_st.add_argument("--preview", action="store_true", help="Fast 50%% hardware preview render")
    p_st.add_argument("--no-loudnorm", action="store_true", help="Skip -14 LUFS loudness normalization")
    p_st.add_argument(
        "--quality-profile",
        default="master_max",
        choices=list(EXPORT_QUALITY_PROFILES.keys()),
        help="Export quality profile (default: master_max)",
    )
    p_st.set_defaults(func=cmd_stabilize)

    # motion-blur
    p_mb = sub.add_parser("motion-blur", help="Optical-flow 180-deg cinema motion blur for high-shutter footage (e.g. 50fps @ 1/500s)")
    p_mb.add_argument("--input", "-i", required=True, help="Input video file (.MP4/.MOV)")
    p_mb.add_argument("--output", "-o", default=None, help=f"Output .mp4 path (defaults to {DEFAULT_EXPORT_DIR}/<stem>_motionblur_<angle>deg.mp4)")
    p_mb.add_argument("--mode", "-m", default="cinema", choices=sorted(MOTION_BLUR_MODES.keys()), help="Motion blur preset: subtle (90deg), cinema (180deg), strong (270deg), dreamy (360deg)")
    p_mb.add_argument("--shutter-angle", type=float, default=None, help="Override virtual shutter angle in degrees (5..360; 180 = natural cinema)")
    p_mb.add_argument("--samples", type=int, default=None, help="Sub-frame warp samples (odd int 3..15; default 9)")
    p_mb.add_argument("--quality", default="cinema", choices=["fast", "cinema", "high"], help="Optical flow quality profile (default: cinema)")
    p_mb.add_argument("--no-occlusion-guard", action="store_true", help="Disable forward-backward occlusion gating")
    p_mb.add_argument("--compare", action="store_true", help="Export side-by-side Original | Motion Blur split-screen for QC")
    p_mb.add_argument("--resolution", default="source", help="Output resolution preset ('source', '4k', '16:9', '9:16', etc.)")
    p_mb.add_argument("--fps", default="source", help="Output FPS ('source', '25', '50', '30')")
    p_mb.add_argument("--start-sec", type=float, default=0.0, help="Optional trim in-point (seconds)")
    p_mb.add_argument("--duration-sec", type=float, default=None, help="Optional trim duration (seconds)")
    p_mb.add_argument("--preview", action="store_true", help="Fast 50%% hardware preview render")
    p_mb.add_argument("--no-audio", action="store_true", help="Skip remuxing source audio")
    p_mb.set_defaults(func=cmd_motion_blur)

    # mask-preview
    p_mp = sub.add_parser("mask-preview", help="Export a side-by-side clean + seam-annotated JPEG preview for a multi-clone masked timeline")
    p_mp.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file containing clips[].layers[]")
    p_mp.add_argument("--clip-index", type=int, default=0, help="Index of clip in clips[] to preview (default 0)")
    p_mp.add_argument("--at", type=float, default=0.5, help="Offset in seconds inside the clip to sample (default 0.5)")
    p_mp.add_argument("--preview", action="store_true", help="Sample at 50%% resolution for instant preview")
    p_mp.add_argument("--output", "-o", default=None, help="Optional output JPEG path (defaults to exports/<name>_mask_preview.jpg)")
    p_mp.set_defaults(func=cmd_mask_preview)

    # reframe (dynamic YuNet + L1 optimal-path auto-reframe)
    p_rf = sub.add_parser("reframe", help="Dynamic Auto-Reframe (YuNet face tracking + L1 optimal-path 16:9 -> 9:16)")
    p_rf.add_argument("--input", "-i", required=True, help="Input video file (.MP4/.MOV)")
    p_rf.add_argument("--output", "-o", default=None, help=f"Output .mp4 path (defaults to {DEFAULT_EXPORT_DIR}/<stem>_reframe_<mode>.mp4)")
    p_rf.add_argument("--mode", "-m", default="track_face", choices=sorted(AUTO_REFRAME_MODES.keys()), help="Tracking smoothness: gentle, track_face, dynamic")
    p_rf.add_argument("--resolution", default="9:16", help="Target aspect/resolution preset (default 9:16)")
    p_rf.add_argument("--fps", default="source", help="Output FPS (default source)")
    p_rf.add_argument("--crop-scale", type=float, default=1.0, help="Additional focal crop scale (default 1.0)")
    p_rf.add_argument("--start-sec", type=float, default=0.0, help="Optional trim in-point (sec)")
    p_rf.add_argument("--duration-sec", type=float, default=None, help="Optional trim duration (sec)")
    p_rf.add_argument("--compare", action="store_true", help="Export side-by-side Static Center | Auto-Reframe comparison")
    p_rf.add_argument("--preview", action="store_true", help="Fast 50%% resolution preview")
    p_rf.set_defaults(func=cmd_reframe)

    # match-look (optional reference photo/video -> 3D .cube LUT + relight comparison)
    p_ml = sub.add_parser("match-look", help="Generate a 3D .cube LUT + opt-in subject_relight comparison from a reference photo/video (prefer optical 'alexandra_golden_slate' preset for zero flicker)")
    p_ml.add_argument("--source", "-s", required=True, help="Raw camera video or frame (.MP4/.MOV/.jpg)")
    p_ml.add_argument("--reference", "-r", required=True, help="Golden-standard graded reference photo or video")
    p_ml.add_argument("--output", "-o", default=None, help="Output .cube LUT path (default models/luts/golden_look.cube)")
    p_ml.add_argument("--source-sec", type=float, default=0.0, help="Timestamp in source video (sec)")
    p_ml.add_argument("--ref-sec", type=float, default=0.0, help="Timestamp in reference video if video (sec)")
    p_ml.add_argument("--crop-scale", type=float, default=1.24, help="Source crop scale to match reference framing (default 1.24)")
    p_ml.add_argument("--focus-xy", default="0.50,0.44", help="Source focal center x,y (default 0.50,0.44)")
    p_ml.add_argument("--compare-jpg", default=None, help="Output 3-panel RAW|MATCHED|REFERENCE comparison JPEG")
    p_ml.add_argument("--title", default=None, help="LUT title")
    p_ml.set_defaults(func=cmd_match_look)

    # reel (1-command end-to-end Instagram Reel workflow)
    p_reel = sub.add_parser("reel", help="1-command Reel pipeline: analyze -> draft -> check -> storyboard -> render (instagram_max)")
    p_reel.add_argument("--input", "-i", required=True, help="Raw Sony/iPhone video clip")
    p_reel.add_argument("--preset", "-p", default="alexandra_golden_slate", help="Studio preset (default: alexandra_golden_slate)")
    p_reel.add_argument("--timeline", "-t", default=None, help="Optional timeline JSON output path (default projects/<stem>_reel.json)")
    p_reel.add_argument("--output", "-o", default=None, help=f"Optional output .mp4 path (default {DEFAULT_EXPORT_DIR}/<stem>_reel.mp4)")
    p_reel.add_argument("--stop-at", default="render", choices=["draft", "storyboard", "render"], help="Stop early for review (default: render)")
    p_reel.add_argument("--quality-profile", default="instagram_max", choices=list(EXPORT_QUALITY_PROFILES.keys()), help="Export profile (default: instagram_max)")
    p_reel.add_argument("--no-transcribe", action="store_true", help="Skip Whisper transcription (silent B-roll)")
    p_reel.add_argument("--no-auto-cut", action="store_true", help="Keep full clip without cutting silences")
    p_reel.add_argument("--drop-retakes", action="store_true", help="Auto-drop false-start retakes")
    p_reel.add_argument("--drop-bloopers", action="store_true", help="Auto-drop setup/wrap-up blooper chatter")
    p_reel.add_argument("--language", "-l", default="ro", help="Whisper language (default: ro)")
    p_reel.add_argument("--model", "-m", default="large-v3-turbo", help="Whisper model size")
    p_reel.add_argument("--preview", action="store_true", help="50%% hardware preview render")
    p_reel.add_argument("--cover", action="store_true", help="Also export Instagram cover (_cover.jpg)")
    p_reel.add_argument("--cover-top-text", default=None, help="Brand cover black tilted +3 deg top banner text")
    p_reel.add_argument("--cover-bottom-lines", nargs="+", default=None, help="Brand cover deep green bottom banner lines")
    p_reel.add_argument("--cover-timestamp", type=float, default=None, help="Optional cover timestamp (sec)")
    p_reel.add_argument("--no-fast-path", action="store_true", help="Force Python FX pipeline")
    p_reel.set_defaults(func=cmd_reel)

    # export-otio
    p_otio = sub.add_parser("export-otio", help="Export a timeline JSON to OpenTimelineIO (.otio) for DaVinci Resolve / Premiere Pro")
    p_otio.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_otio.add_argument("--output", "-o", default=None, help="Output .otio path (defaults to exports/<stem>.otio)")
    p_otio.set_defaults(func=cmd_export_otio)

    # clean-cache
    p_cc = sub.add_parser("clean-cache", help="Prune old or excess normalized video cache files in models/norm_clips")
    p_cc.add_argument("--max-mb", type=float, default=2048.0, help="Max cache size in MB (default 2048)")
    p_cc.add_argument("--max-days", type=float, default=14.0, help="Max file age in days (default 14)")
    p_cc.add_argument("--all", action="store_true", help="Clear all files in models/norm_clips")
    p_cc.set_defaults(func=cmd_clean_cache)

    return p


if __name__ == "__main__":
    parser = build_parser()
    parsed_args = parser.parse_args()
    parsed_args.func(parsed_args)
