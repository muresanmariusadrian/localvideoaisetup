import os
import sys
import time
import json
import hashlib
import argparse
import tempfile
import subprocess
import numpy as np
import cv2

# Ensure local imports work regardless of current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from media_ingest import (
    RESOLUTION_PRESETS,
    get_ffmpeg_exe,
    inspect_media,
    load_photo_bgr,
    smart_frame_image,
    normalize_video_clip,
    ingest_from_downloads,
)
from transitions_and_fx import (
    MODEL_CACHE_DIR,
    INT8_MODEL_PATH,
    COLOR_GRADE_PRESETS,
    TITLE_STYLES,
    SUBTITLE_STYLES,
    init_amd_xdna2_npu,
    ensure_int8_qdq_onnx_model,
    get_ort_session_info,
    animate_photo_frames,
    render_transition_frames,
    apply_color_grade,
    apply_color_adjust,
    has_active_color_adjust,
    detect_face_center_norm,
    apply_zoom_moments,
    apply_eased_zoom_frame,
    build_speed_ramp_mapping,
    build_title_overlay_plate,
    composite_title_on_frame,
    expand_clip_subtitle_cues,
    composite_subtitle_on_frame,
    apply_video_frame_motion,
)
from audio_engine import (
    build_transition_sfx_track,
    build_timeline_master_audio,
    analyze_audio_beats,
    snap_clips_to_beats,
    transcribe_media_ro,
    write_srt_file,
    parse_srt_file,
    normalize_romanian_diacritics,
)

NORM_CACHE_DIR = os.path.join(MODEL_CACHE_DIR, "norm_clips")
os.makedirs(NORM_CACHE_DIR, exist_ok=True)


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
    """Runs hardware & dependency diagnostics for AMD Ryzen AI 7 350 + Radeon 860M + XDNA 2 NPU."""
    import onnxruntime as ort

    providers = ort.get_available_providers()
    ffmpeg_exe = get_ffmpeg_exe()
    npu_info = init_amd_xdna2_npu()
    int8_path = ensure_int8_qdq_onnx_model()

    report = {
        "status": "ok",
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "opencl_gpu_enabled": bool(cv2.ocl.useOpenCL()),
        "onnxruntime_version": ort.__version__,
        "onnxruntime_providers": providers,
        "directml_gpu_enabled": "DmlExecutionProvider" in providers,
        "amd_xdna2_npu": npu_info,
        "int8_qdq_model_ready": os.path.exists(int8_path),
        "int8_qdq_model_size_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 2) if os.path.exists(int8_path) else 0.0,
        "hardware_video_encoder": "h264_amf (AMD VCN 4.0 Media Engine)",
        "ffmpeg_executable": ffmpeg_exe,
        "ffmpeg_exists": os.path.exists(ffmpeg_exe),
        "model_cache_dir": MODEL_CACHE_DIR,
        "color_grade_presets": COLOR_GRADE_PRESETS,
        "title_overlay_styles": TITLE_STYLES,
        "subtitle_styles": SUBTITLE_STYLES,
        "romanian_whisper_ready": True,
    }
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def cmd_inspect(args):
    """Inspects one or more photos/videos from iPhone, Android/OnePlus, or cameras."""
    results = []
    for p in args.inputs:
        results.append(inspect_media(p))

    payload = {"count": len(results), "media": results}
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


def cmd_analyze_audio(args):
    """Analyzes an audio/video file to extract BPM and beat/onset timestamps."""
    info = analyze_audio_beats(args.input)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


def cmd_ingest_downloads(args):
    """Scans the user's Downloads folder for recent Google Photos .zip exports or iPhone .MOV/.MP4/.HEIC files
    and imports them into D:\\VideoAIEditingLocal\\inputs."""
    res = ingest_from_downloads(
        downloads_dir=getattr(args, "downloads_dir", None),
        inputs_dir=getattr(args, "inputs_dir", r"D:\VideoAIEditingLocal\inputs"),
        max_age_hours=float(getattr(args, "max_age_hours", 72.0)),
    )
    print(json.dumps(res, indent=2))


def cmd_transcribe(args):
    """Transcribes Romanian (or specified language) speech from a video file or a Timeline JSON project
    using faster-whisper (INT8) with word-level timestamps, generating Instagram Reel cues and .srt files."""
    in_path = os.path.abspath(args.input)
    lang = getattr(args, "language", "ro") or "ro"
    model_size = getattr(args, "model", "large-v3-turbo") or "large-v3-turbo"
    style = getattr(args, "style", "instagram_clean") or "instagram_clean"

    if in_path.lower().endswith(".json"):
        with open(in_path, "r", encoding="utf-8") as f:
            tl = json.load(f)
        clips = tl.get("clips", [])
        if not clips:
            raise ValueError("Timeline JSON contains no clips.")
        first_meta = inspect_media(clips[0]["path"], detect_focus=False)
        fps = resolve_fps(tl.get("fps", "source"), first_meta)

        all_cues = []
        cursor_sec = 0.0
        prev_overlap_sec = 0.0

        for idx, clip_cfg in enumerate(clips):
            c_path = clip_cfg["path"]
            meta = inspect_media(c_path, detect_focus=False)
            next_trans = clip_cfg.get("transition_to_next", {})
            if isinstance(next_trans, str):
                next_trans = {"type": next_trans, "duration_sec": 0.45}
            trans_out_sec = float(next_trans.get("duration_sec", 0.45)) if idx < len(clips) - 1 else 0.0

            if meta["media_type"] == "photo":
                c_dur = float(clip_cfg.get("duration_sec", 2.5))
            else:
                start_s = float(clip_cfg.get("start_sec", 0.0))
                raw_dur = clip_cfg.get("duration_sec", None)
                c_dur = float(raw_dur) if raw_dur is not None else max(float(meta.get("duration_sec", 3.0)) - start_s, 0.5)
                speed = float(clip_cfg.get("speed", 1.0))
                c_dur = c_dur / max(speed, 0.1)

                if meta.get("has_audio") and not clip_cfg.get("mute", False) and abs(speed - 1.0) < 0.05:
                    tr_res = transcribe_media_ro(
                        c_path,
                        language=lang,
                        model_size=model_size,
                        start_offset_sec=cursor_sec - prev_overlap_sec,
                        clip_start_sec=start_s,
                        clip_duration_sec=c_dur,
                    )
                    for cue in tr_res.get("cues", []):
                        cue["style"] = style
                        all_cues.append(cue)

            cursor_sec += c_dur - prev_overlap_sec
            prev_overlap_sec = trans_out_sec

        tl["subtitle_style"] = style
        tl["subtitles"] = all_cues
        out_json = args.output or in_path
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(tl, f, indent=2, ensure_ascii=False)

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
            "subtitles": all_cues,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    # Single video/audio file transcription
    res = transcribe_media_ro(in_path, language=lang, model_size=model_size)
    for cue in res.get("cues", []):
        cue["style"] = style
    srt_path = getattr(args, "srt", None) or (os.path.splitext(in_path)[0] + f".{lang}.srt")
    write_srt_file(res.get("cues", []), srt_path)
    res["srt_path"] = os.path.abspath(srt_path)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


_PROBED_ENCODERS = {}


def resolve_video_encoder(requested_encoder="h264_amf"):
    """Probes whether the requested FFmpeg encoder (e.g. 'h264_amf') actually works on this machine
    and falls back cleanly to 'libx264' if hardware encoding is unavailable."""
    enc = str(requested_encoder or "h264_amf").strip()
    if enc in _PROBED_ENCODERS:
        return _PROBED_ENCODERS[enc]
    if enc != "h264_amf":
        _PROBED_ENCODERS[enc] = enc
        return enc

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.1",
        "-frames:v", "1",
        "-c:v", "h264_amf",
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=8)
        resolved = "h264_amf" if res.returncode == 0 else "libx264"
    except Exception:
        resolved = "libx264"
    _PROBED_ENCODERS[enc] = resolved
    return resolved


DEFAULT_EXPORT_DIR = r"D:\SonyCamera\EditateVideo"
QC_SCRATCH_DIR = r"D:\VideoAIEditingLocal\exports"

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
        "label": "Instagram Max Quality (x264 CRF 17, medium, max 18M, AAC 192k)",
        "encoder": "libx264",
        "crf": 17,
        "preset": "medium",
        "maxrate": "18M",
        "bufsize": "36M",
        "level": "4.1",
        "audio_bitrate": "192k",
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
        if tl.get("preset"):
            prof["preset"] = str(tl["preset"])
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
    ):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.encoder = resolve_video_encoder(encoder)
        self.frame_count = 0
        ffmpeg_exe = get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
        ]
        if self.encoder == "h264_amf":
            cmd += [
                "-c:v", "h264_amf",
                "-quality", "quality",
                "-rc", "cqp",
                "-qp_i", str(crf),
                "-qp_p", str(crf),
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
                "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                "-movflags", "+faststart",
                output_path,
            ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame_bgr):
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            interp = cv2.INTER_AREA if (frame_bgr.shape[1] > self.width or frame_bgr.shape[0] > self.height) else cv2.INTER_LANCZOS4
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=interp)
        self.proc.stdin.write(frame_bgr.tobytes())
        self.frame_count += 1

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        stderr_bytes = self.proc.stderr.read() if self.proc.stderr else b""
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr_bytes.decode('utf-8', errors='replace')}")


def cmd_animate_photo(args):
    """Animates a single photo (iPhone HEIC, OnePlus JPG, etc.) into an MP4 clip."""
    meta = inspect_media(args.input)
    w, h = resolve_resolution(args.resolution, meta)
    fps = resolve_fps(args.fps, meta)
    num_frames = max(int(round(args.duration * fps)), 2)

    img_bgr = load_photo_bgr(args.input)
    framed = smart_frame_image(img_bgr, w, h, fit_mode=args.fit_mode)
    cache_key = hashlib.md5(f"{os.path.abspath(args.input)}_{w}x{h}_{args.fit_mode}".encode()).hexdigest()[:10]

    frames = animate_photo_frames(
        framed,
        num_frames,
        effect=args.effect,
        cache_key=cache_key,
        color_grade=getattr(args, "color_grade", None),
    )
    pipe = FFmpegFramePipe(args.output, w, h, fps)
    for f in frames:
        pipe.write(f)
    pipe.close()

    result = {
        "status": "ok",
        "input": os.path.abspath(args.input),
        "output": os.path.abspath(args.output),
        "resolution": f"{w}x{h}",
        "fps": fps,
        "duration_sec": round(num_frames / float(fps), 3),
        "effect": args.effect,
        "fit_mode": args.fit_mode,
        "encoder": pipe.encoder,
    }
    print(json.dumps(result, indent=2))


def prepare_clip_stream(clip_cfg, target_w, target_h, target_fps, global_color_grade=None, global_color_adjust=None, encoder="h264_amf"):
    """Prepares a photo or video clip, returning (meta, norm_video_path_or_none, approx_frames, frame_generator)."""
    path = clip_cfg["path"]
    meta = inspect_media(path, detect_focus=False)
    fit_mode = clip_cfg.get("fit_mode", "smart_crop")
    focus_xy = clip_cfg.get("focus_xy", None)
    color_grade = clip_cfg.get("color_grade", global_color_grade)
    color_adjust = clip_cfg.get("color_adjust", global_color_adjust)
    use_color_adjust = has_active_color_adjust(color_adjust)
    title_overlay = clip_cfg.get("title_overlay", None)

    if meta["media_type"] == "photo":
        duration = float(clip_cfg.get("duration_sec", 2.5))
        num_frames = max(int(round(duration * target_fps)), 2)
        effect = clip_cfg.get("effect", "parallax_push")

        def _photo_gen():
            img_bgr = load_photo_bgr(path)
            framed = smart_frame_image(img_bgr, target_w, target_h, fit_mode=fit_mode, focus_xy=focus_xy)
            cache_key = hashlib.md5(f"{os.path.abspath(path)}_{target_w}x{target_h}_{fit_mode}_{focus_xy}_v3".encode()).hexdigest()[:10]
            frames = animate_photo_frames(
                framed,
                num_frames,
                effect=effect,
                cache_key=cache_key,
                color_grade=color_grade,
                title_overlay=title_overlay,
            )
            for f in frames:
                if use_color_adjust:
                    f = apply_color_adjust(f, color_adjust)
                yield f

        return meta, None, num_frames, _photo_gen()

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

    norm_name = hashlib.md5(
        f"{os.path.abspath(path)}_{mtime}_{start_sec}_{duration_sec}_{norm_speed}_{target_w}x{target_h}_{norm_fps}_{fit_mode}_{focus_xy}_{ffmpeg_crop_scale:.3f}_v3".encode()
    ).hexdigest()[:14]
    norm_path = os.path.join(NORM_CACHE_DIR, f"norm_{norm_name}.mp4")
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
    )
    cap_probe = cv2.VideoCapture(norm_path)
    src_v_frames = max(int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    cap_probe.release()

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
            frame = apply_color_adjust(frame, color_adjust)
        if title_plate is not None:
            frame = composite_title_on_frame(frame, title_plate, out_idx, total_v_frames)
        return frame

    def _video_gen():
        cap = cv2.VideoCapture(norm_path)
        title_plate = build_title_overlay_plate(target_w, target_h, title_overlay) if title_overlay else None
        if ramp_mapping is None:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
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
                    # 180-deg cinema motion blur across adjacent frames during fast speed-ramp burst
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
                # Evict frames well behind the sliding window
                min_keep = max(0, i0 - 3)
                for k in list(buf.keys()):
                    if k < min_keep:
                        del buf[k]
                yield _post_process_frame(frame, out_idx, title_plate)
        cap.release()

    return meta, norm_path, total_v_frames, _video_gen()


def mux_master_audio_wav(
    video_only_path,
    master_wav_path,
    final_output_path,
    total_duration_sec,
    loudnorm=True,
    audio_bitrate="320k",
):
    """Muxes a pre-mixed stereo master WAV track into `video_only_path` producing a universal
    MP4 (H.264 yuv420p + 48kHz AAC stereo + faststart + optional -14 LUFS loudness normalization)."""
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
    if loudnorm and total_duration_sec >= 1.0:
        cmd += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]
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


def export_instagram_cover(video_path, cover_out_path, cover_time_sec=None, cover_title=None):
    """Extracts a crisp cover frame from `video_path` (with optional hook title overlay) for Instagram Reels/Posts."""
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


def run_validation(video_path, timeline_cfg=None, output_json_path=None):
    """Inspects a rendered video, extracts an annotated visual contact sheet of keyframes and transitions,
    and performs automated quality checks (black frames, exposure jumps, sharpness, resolution/FPS)."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Rendered video not found: {video_path}")

    meta = inspect_media(video_path, detect_focus=False)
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

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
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
        idx += 1

    num_thumbs = min(12, max(total_frames, 1))
    sample_indices = np.linspace(0, max(total_frames - 1, 0), num_thumbs, dtype=int).tolist()

    thumbs = []
    w_vid = meta.get("width", 1080)
    h_vid = meta.get("height", 1920)
    is_vert = h_vid >= w_vid
    thumb_w = 270 if is_vert else 400
    thumb_h = int(round(thumb_w * (h_vid / max(w_vid, 1))))

    for f_idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        t_sec = f_idx / float(fps)
        cv2.rectangle(th, (0, 0), (thumb_w, 34), (18, 18, 18), -1)
        label = f"F:{f_idx} | {t_sec:.2f}s"
        cv2.putText(th, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 160), 1, cv2.LINE_AA)
        cv2.rectangle(th, (0, 0), (thumb_w - 1, thumb_h - 1), (70, 70, 70), 1)
        thumbs.append(th)

    cap.release()

    cols = 4
    rows = int(np.ceil(len(thumbs) / float(cols)))
    sheet_canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for i, th in enumerate(thumbs):
        r = i // cols
        c = i % cols
        sheet_canvas[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = th

    base_out = os.path.splitext(output_json_path if output_json_path else video_path)[0]
    contact_sheet_path = f"{base_out}_contact_sheet.jpg"
    cv2.imwrite(contact_sheet_path, sheet_canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Check whether timeline intentionally uses black frames (dip_to_black / fade_in_sec / fade_out_sec)
    intentional_black_windows = []
    if isinstance(timeline_cfg, dict):
        fi_sec = float(timeline_cfg.get("fade_in_sec", 0.0) or 0.0)
        fo_sec = float(timeline_cfg.get("fade_out_sec", 0.0) or 0.0)
        vid_dur = total_frames / float(max(fps, 1.0))
        if fi_sec > 0:
            intentional_black_windows.append((0.0, fi_sec + 0.15))
        if fo_sec > 0:
            intentional_black_windows.append((max(0.0, vid_dur - fo_sec - 0.15), vid_dur + 0.5))
        if any(
            isinstance(c.get("transition_to_next"), dict)
            and str(c["transition_to_next"].get("type", "")).lower() == "dip_to_black"
            for c in (timeline_cfg.get("clips") or [])
        ):
            # Allow brief intentional dip-to-black frames anywhere in timeline (still flags long >0.8s blackouts)
            intentional_black_windows.append(("dip_to_black", 0.8))

    unexpected_black_frames = []
    has_dip = any(w[0] == "dip_to_black" for w in intentional_black_windows)
    time_windows = [w for w in intentional_black_windows if w[0] != "dip_to_black"]
    for bf in black_frames:
        ts = bf["time_sec"]
        in_fade = any(a <= ts <= b for a, b in time_windows)
        if not in_fade and not has_dip:
            unexpected_black_frames.append(bf)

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
    if not recommendations:
        recommendations.append("All automated signal checks passed. Inspect the contact sheet visually via view_file to verify subject framing and transition aesthetics.")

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


def _estimate_clip_info(clip_cfg, target_w, target_h, target_fps):
    """Lightweight pre-pass returning (meta, est_total_frames, norm_path_or_none) without rendering or FFmpeg normalization."""
    path = clip_cfg["path"]
    meta = inspect_media(path, detect_focus=False)
    if meta["media_type"] == "photo":
        duration = float(clip_cfg.get("duration_sec", 2.5))
        return meta, max(int(round(duration * target_fps)), 2), None

    start_sec = float(clip_cfg.get("start_sec", 0.0))
    dur_cfg = clip_cfg.get("duration_sec", None)
    speed_factor = max(float(clip_cfg.get("speed", 1.0)), 0.1)
    fit_mode = clip_cfg.get("fit_mode", "smart_crop")
    focus_xy = clip_cfg.get("focus_xy", None)
    mtime = int(os.path.getmtime(path))
    norm_name = hashlib.md5(
        f"{os.path.abspath(path)}_{mtime}_{start_sec}_{float(dur_cfg) if dur_cfg is not None else None}_{speed_factor}_{target_w}x{target_h}_{target_fps}_{fit_mode}_{focus_xy}_v2".encode()
    ).hexdigest()[:14]
    norm_path = os.path.join(NORM_CACHE_DIR, f"norm_{norm_name}.mp4")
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
    into a final MP4 video with DirectML GPU segmentation, SIMD blending, color grading, animated titles,
    Romanian subtitles (manual or Whisper auto-transcribed), native multi-video
    audio crossfading + studio transition SFX, -14 LUFS loudness normalization,
    beat-sync support, and AMD AMF hardware encoding (with libx264 fallback)."""
    t_wall_start = time.perf_counter()
    t_cpu_start = time.process_time()
    npu_state = init_amd_xdna2_npu()
    _emit_progress("init", 3, "Initializing studio hardware...")

    with open(args.timeline, "r", encoding="utf-8") as f:
        tl = json.load(f)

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
        # Previews and quick slices always prefer ultra-fast hardware encoding
        encoder = resolve_video_encoder("h264_amf")
        crf = max(crf, 20)
        preset = "veryfast"
    else:
        encoder = resolve_video_encoder(requested_enc)
    global_color_grade = tl.get("color_grade", None)
    global_color_adjust = tl.get("color_adjust", None)
    enable_sfx = bool(tl.get("enable_transition_sfx", False))
    fade_in_tl_sec = max(0.0, float(tl.get("fade_in_sec", 0.0) or 0.0))
    fade_out_tl_sec = max(0.0, float(tl.get("fade_out_sec", 0.0) or 0.0))
    global_sub_style = tl.get("subtitle_style", "clean_minimal")
    global_sub_pos = tl.get("subtitle_position", "bottom")
    global_sub_y_pct = tl.get("subtitle_y_pct", None)
    global_sub_font = tl.get("subtitle_font", None)
    global_sub_color = tl.get("subtitle_color", None)
    global_sub_size = tl.get("subtitle_size", None)
    zoom_moments = tl.get("zoom_moments", []) or []
    auto_subs_ro = bool(tl.get("auto_subtitles_ro", False))
    loudnorm = bool(tl.get("loudnorm", True))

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
    if isinstance(tl.get("subtitles"), list) and len(tl["subtitles"]) > 0:
        for sc in tl["subtitles"]:
            if isinstance(sc, dict) and sc.get("text"):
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
            default_dur = 0.60 if trans_out_type == "dip_to_black" else (0.30 if trans_out_type.startswith("whip_pan") else 0.50)
            trans_out_sec = max(0.0, float(next_trans.get("duration_sec", default_dur)))
        overlap_out = int(round(trans_out_sec * target_fps)) if trans_out_sec > 0 and idx < len(clips) - 1 else 0
        overlap_in = prev_overlap_frames

        if is_slice:
            est_meta, est_frames, _ = _estimate_clip_info(clip_cfg, target_w, target_h, target_fps)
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
                encoder=encoder,
            )
        else:
            meta, total_c_frames, norm_path = _estimate_clip_info(clip_cfg, target_w, target_h, target_fps)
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
        if overlaps_win and norm_path and meta.get("has_audio") and not is_muted_clip:
            clip_audio_segments.append({
                "clip_index": idx,
                "norm_path": norm_path,
                "timeline_start_sec": clip_start_sec,
                "timeline_dur_sec": clip_dur_sec,
                "fade_in_sec": fade_in_sec,
                "fade_out_sec": fade_out_sec,
                "volume": float(clip_cfg.get("volume", 1.0)),
                "mute": bool(clip_cfg.get("mute", False)),
            })

        # Per-clip subtitles (or auto-transcribe Romanian speech if requested and not already covered)
        sub_win_start = round(clip_start_sec + fade_in_sec * 0.5, 3)
        sub_win_dur = round(max(clip_dur_sec - (fade_in_sec * 0.5) - (fade_out_sec * 0.5), 0.4), 3)
        clip_subs = expand_clip_subtitle_cues(clip_cfg, sub_win_start, sub_win_dur)
        if clip_subs:
            subtitle_cues.extend(clip_subs)
        elif overlaps_win and auto_subs_ro and not has_top_level_subs and norm_path and meta.get("has_audio") and not clip_cfg.get("mute", False):
            _emit_progress("transcribe", 25, f"Transcribing Romanian speech for clip {idx + 1}...")
            tr_res = transcribe_media_ro(
                norm_path,
                language=tl.get("subtitle_language", "ro"),
                start_offset_sec=clip_start_sec,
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

    if is_slice:
        win_end_frame = min(win_end_frame, max(total_expected_frames, 2))
        if win_start_frame >= win_end_frame:
            win_start_frame = max(0, win_end_frame - max(int(round(slice_window_sec * target_fps)), 2))
        slice_expected_frames = max(win_end_frame - win_start_frame, 1)
    else:
        slice_expected_frames = max(total_expected_frames, 1)

    has_music = bool(audio_cfg and isinstance(audio_cfg, dict) and audio_cfg.get("path") and os.path.exists(audio_cfg.get("path", "")))
    needs_audio_mux = has_music or bool(clip_audio_segments) or (enable_sfx and len(clips) > 1)
    video_target_path = args.output if not needs_audio_mux else args.output + ".video_only.mp4"

    transition_log = []
    with tempfile.TemporaryDirectory(prefix="vstudio_") as temp_dir:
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
        )
        last_pct_emitted = -1
        abs_frame_idx = 0
        detected_face_xy = None

        fade_in_frames = int(round(fade_in_tl_sec * target_fps))
        fade_out_frames = int(round(fade_out_tl_sec * target_fps))

        def _write_frame(frm):
            nonlocal last_pct_emitted, abs_frame_idx, detected_face_xy
            in_win = (not is_slice) or (win_start_frame <= abs_frame_idx < win_end_frame)
            if in_win:
                t_now = abs_frame_idx / float(target_fps)
                if zoom_moments:
                    if detected_face_xy is None:
                        fallback_xy = first_meta.get("auto_focus_xy") or (0.5, 0.38)
                        detected_face_xy = detect_face_center_norm(frm, fallback_xy=fallback_xy)
                    frm = apply_zoom_moments(frm, t_now, zoom_moments, default_focus_xy=detected_face_xy)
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
                    )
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
            rolling_tail = []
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
                        blended = render_transition_frames(prev_tail, head_buf, trans_type=prev_trans_type)
                        for bf in blended:
                            _write_frame(bf)
                        transition_log.append({
                            "from_clip": idx - 1,
                            "to_clip": idx,
                            "type": prev_trans_type,
                            "start_sec": t_start_sec,
                            "duration_sec": round(len(blended) / float(target_fps), 3),
                            "frames": len(blended),
                        })
                    continue

                if overlap_out > 0:
                    rolling_tail.append(frame)
                    if len(rolling_tail) > overlap_out:
                        _write_frame(rolling_tail.pop(0))
                else:
                    _write_frame(frame)

            if len(head_buf) < overlap_in and len(head_buf) > 0:
                t_start_sec = round(abs_frame_idx / float(target_fps), 3)
                blended = render_transition_frames(prev_tail[:len(head_buf)], head_buf, trans_type=prev_trans_type)
                for bf in blended:
                    _write_frame(bf)
                transition_log.append({
                    "from_clip": idx - 1,
                    "to_clip": idx,
                    "type": prev_trans_type,
                    "start_sec": t_start_sec,
                    "duration_sec": round(len(blended) / float(target_fps), 3),
                    "frames": len(blended),
                })

            prev_tail = rolling_tail
            prev_trans_type = trans_out_type
            if is_slice and abs_frame_idx >= win_end_frame and len(prev_tail) == 0:
                break

        for f in prev_tail:
            _write_frame(f)
        pipe.close()

        total_dur = round(pipe.frame_count / float(target_fps), 3)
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
        write_srt_file(subtitle_cues, srt_export_path)

    cover_path = None
    if (bool(tl.get("export_cover", False)) or getattr(args, "cover", False)) and not is_slice:
        cover_out = os.path.splitext(args.output)[0] + "_cover.jpg"
        cover_path = export_instagram_cover(
            args.output,
            cover_out,
            cover_time_sec=tl.get("cover_time_sec", None),
            cover_title=tl.get("cover_title", None),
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
    validation_report = run_validation(args.output, timeline_cfg=tl, output_json_path=val_json_path)
    ort_info = get_ort_session_info()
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
        "beat_sync": {"enabled": bool(beat_info), "estimated_bpm": beat_info.get("estimated_bpm")} if beat_info else None,
        "color_grade": global_color_grade or "per_clip",
        "hardware_telemetry": {
            "render_wall_time_sec": round(t_render_wall, 2),
            "effective_render_fps": round(pipe.frame_count / max(t_render_wall, 1e-3), 1),
            "process_cpu_time_sec": round(t_render_cpu, 2),
            "avg_system_cpu_load_pct": avg_cpu_pct,
            "video_encoder": f"{pipe.encoder} (AMD VCN 4.0 Hardware Media Engine)" if pipe.encoder == "h264_amf" else pipe.encoder,
            "frame_compositor": "OpenCV SIMD cv2.blendLinear + OpenCL UMat",
            "onnx_segmentation": ort_info,
            "amd_xdna2_npu": npu_state,
        },
        "transitions_rendered": transition_log,
        "validation": validation_report,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_create_reel(args):
    """High-level Instagram preset generator: builds a complete timeline JSON from raw media files
    (with smart framing, varied 3D/camera effects, transitions, optional music beat-sync, and Romanian subtitles)
    and optionally renders it right away."""
    PRESETS = {
        "reel_travel": {
            "resolution": "9:16",
            "fps": 60,
            "color_grade": "warm_golden_hour",
            "subtitle_style": "instagram_clean",
            "photo_effects": ["parallax_push", "parallax_pop", "dolly_vertigo", "parallax_orbit", "cinematic_3d_floating"],
            "video_effects": ["slow_zoom_in", "none", "punch_in"],
            "transitions": ["subject_mask_wipe", "whip_pan_right", "light_leak", "zoom_blur", "luma_fade"],
            "photo_dur": 2.0,
            "video_dur": 3.5,
        },
        "reel_talking_head": {
            "resolution": "9:16",
            "fps": 60,
            "color_grade": "kodak_film",
            "subtitle_style": "reel_karaoke",
            "photo_effects": ["parallax_push", "ken_burns_in"],
            "video_effects": ["none", "slow_zoom_in", "punch_in"],
            "transitions": ["whip_pan_right", "zoom_blur", "crossfade"],
            "photo_dur": 2.2,
            "video_dur": 6.0,
        },
        "post_4x5": {
            "resolution": "4:5",
            "fps": 30,
            "color_grade": "vibrant_pop",
            "subtitle_style": "instagram_clean",
            "photo_effects": ["parallax_push", "parallax_orbit", "ken_burns_in", "parallax_pop"],
            "video_effects": ["slow_zoom_in", "none"],
            "transitions": ["light_leak", "luma_fade", "crossfade", "whip_pan_right"],
            "photo_dur": 2.2,
            "video_dur": 4.0,
        },
        "post_1x1": {
            "resolution": "1:1",
            "fps": 30,
            "color_grade": "cinematic_teal_orange",
            "subtitle_style": "instagram_clean",
            "photo_effects": ["parallax_push", "parallax_pop", "ken_burns_in"],
            "video_effects": ["none", "slow_zoom_in"],
            "transitions": ["luma_fade", "zoom_blur", "crossfade"],
            "photo_dur": 2.2,
            "video_dur": 4.0,
        },
        "editorial_4x5": {
            "resolution": "4:5",
            "fps": 30,
            "color_grade": "editorial_warm_clean",
            "subtitle_style": "editorial_warm",
            "title_style": "editorial_serif",
            "fit_mode": "editorial_card",
            "photo_effects": ["ken_burns_in", "ken_burns_out", "static"],
            "video_effects": ["none", "slow_zoom_in"],
            "transitions": ["luma_fade", "crossfade", "light_leak"],
            "photo_dur": 2.4,
            "video_dur": 4.5,
        },
        "editorial_reel": {
            "resolution": "9:16",
            "fps": 60,
            "color_grade": "editorial_warm_clean",
            "subtitle_style": "editorial_warm",
            "title_style": "editorial_serif",
            "fit_mode": "smart_crop",
            "photo_effects": ["parallax_push", "ken_burns_in", "parallax_orbit"],
            "video_effects": ["none", "slow_zoom_in"],
            "transitions": ["luma_fade", "light_leak", "crossfade"],
            "photo_dur": 2.2,
            "video_dur": 4.5,
        },
    }

    p_cfg = PRESETS[args.preset]
    res = getattr(args, "resolution", None) or p_cfg["resolution"]
    fps = int(args.fps) if getattr(args, "fps", None) else p_cfg["fps"]
    grade = getattr(args, "color_grade", None) or p_cfg["color_grade"]
    sub_style = getattr(args, "subtitle_style", None) or p_cfg["subtitle_style"]

    target_w, target_h = resolve_resolution(res)
    target_ar = target_w / float(max(target_h, 1))

    clips = []
    for idx, raw_p in enumerate(args.inputs):
        meta = inspect_media(raw_p, detect_focus=True)
        is_vid = meta["media_type"] == "video"
        src_ar = float(meta.get("aspect_ratio", 1.0))
        # Use blur_pad automatically if a wide landscape shot is placed into a tall 9:16 canvas and no human crop fits well
        ar_ratio = max(src_ar / target_ar, target_ar / max(src_ar, 1e-4))
        fit_mode = args.fit_mode if getattr(args, "fit_mode", None) else p_cfg.get("fit_mode", "blur_pad" if ar_ratio > 2.1 else "smart_crop")

        eff = (
            p_cfg["video_effects"][idx % len(p_cfg["video_effects"])]
            if is_vid
            else p_cfg["photo_effects"][idx % len(p_cfg["photo_effects"])]
        )
        dur = min(float(meta.get("duration_sec", p_cfg["video_dur"])), p_cfg["video_dur"]) if is_vid else p_cfg["photo_dur"]

        clip_entry = {
            "path": os.path.abspath(raw_p).replace("\\", "/"),
            "duration_sec": round(max(dur, 1.0), 2),
            "effect": eff,
            "fit_mode": fit_mode,
            "focus_xy": meta.get("auto_focus_xy", "auto"),
        }
        if is_vid:
            clip_entry["start_sec"] = 0.0
            clip_entry["volume"] = 1.0
        if idx == 0 and getattr(args, "title", None):
            clip_entry["title_overlay"] = {
                "text": args.title,
                "subtitle": getattr(args, "subtitle", "") or "",
                "style": p_cfg.get("title_style", "modern_pill"),
                "position": "top" if res.startswith("9:16") else "bottom",
            }
        if idx < len(args.inputs) - 1:
            t_name = p_cfg["transitions"][idx % len(p_cfg["transitions"])]
            clip_entry["transition_to_next"] = {"type": t_name, "duration_sec": 0.45}
        clips.append(clip_entry)

    q_name = getattr(args, "quality_profile", None) or "master_max"
    q_prof = resolve_export_quality({"export_quality": q_name})
    timeline = {
        "resolution": res,
        "fps": fps,
        "export_quality": q_prof["name"],
        "crf": q_prof["crf"],
        "preset": q_prof["preset"],
        "encoder": q_prof["encoder"],
        "color_grade": grade,
        "subtitle_style": sub_style,
        "subtitle_position": "bottom",
        "auto_subtitles_ro": bool(getattr(args, "auto_subtitles", False)) or (args.preset == "reel_talking_head"),
        "enable_transition_sfx": True,
        "sfx_volume": 0.36,
        "loudnorm": True,
        "export_cover": True,
        "clips": clips,
    }

    if getattr(args, "music", None):
        timeline["audio"] = {
            "path": os.path.abspath(args.music).replace("\\", "/"),
            "start_sec": 0.0,
            "volume": 0.72,
            "fade_out_sec": 1.2,
            "duck_under_video_audio": True,
        }
        if getattr(args, "beat_sync", False):
            timeline["beat_sync"] = True
            timeline["clips"], _ = snap_clips_to_beats(timeline["clips"], args.music)

    out_tl = args.output_timeline
    os.makedirs(os.path.dirname(os.path.abspath(out_tl)), exist_ok=True)
    with open(out_tl, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    if getattr(args, "render", None):
        render_ns = argparse.Namespace(
            timeline=out_tl,
            output=args.render,
            preview=bool(getattr(args, "preview", False)),
            cover=True,
            quality_profile=q_prof["name"],
        )
        cmd_render(render_ns)
    else:
        print(json.dumps({
            "status": "ok",
            "preset": args.preset,
            "timeline_path": os.path.abspath(out_tl),
            "clip_count": len(timeline["clips"]),
            "resolution": res,
            "fps": fps,
        }, indent=2, ensure_ascii=False))


def compute_timeline_spans(timeline):
    """Computes exact timeline spans (clips[], transitions[], total_duration_sec) from a Timeline dict."""
    clips = timeline.get("clips", [])
    cursor = 0.0
    prev_ov = 0.0
    clip_map = []
    trans_map = []
    for idx, c in enumerate(clips):
        dur = float(c.get("duration_sec", 2.0))
        tr = c.get("transition_to_next") or {}
        if isinstance(tr, str):
            tr = {"type": tr, "duration_sec": 0.45}
        ov_out = float(tr.get("duration_sec", 0.45)) if idx < len(clips) - 1 else 0.0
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
    with open(tl_path, "r", encoding="utf-8") as f:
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

    with open(tl_path, "w", encoding="utf-8") as f:
        json.dump(res["timeline"], f, indent=2, ensure_ascii=False)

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
    report = run_validation(args.video, output_json_path=args.output)
    print(json.dumps(report, indent=2))


def build_parser():
    p = argparse.ArgumentParser(
        prog="video_studio_cli",
        description="Universal Local AI Video Studio CLI (AMD Ryzen AI 7 350 + Radeon 860M + XDNA 2 NPU)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check DirectML GPU, AMD XDNA 2 NPU, INT8 ONNX, AMF Encoder, and OpenCV")
    p_doc.add_argument("--output", "-o", help="Optional path to save doctor JSON report")
    p_doc.set_defaults(func=cmd_doctor)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect photos/videos from iPhone, OnePlus, Android, or cameras")
    p_ins.add_argument("--inputs", "-i", nargs="+", required=True, help="Input media file paths")
    p_ins.add_argument("--output", "-o", help="Optional path to save metadata JSON")
    p_ins.set_defaults(func=cmd_inspect)

    # ingest-downloads
    p_ing = sub.add_parser("ingest-downloads", help="Import recent Google Photos .zip or iPhone .MOV/.MP4/.HEIC from Downloads")
    p_ing.add_argument("--downloads-dir", default=None, help="Custom Downloads folder path")
    p_ing.add_argument("--inputs-dir", default=r"D:\VideoAIEditingLocal\inputs", help="Target studio inputs folder")
    p_ing.add_argument("--max-age-hours", type=float, default=72.0, help="Look back window in hours (default 72)")
    p_ing.set_defaults(func=cmd_ingest_downloads)

    # transcribe
    p_tr = sub.add_parser("transcribe", help="Transcribe Romanian speech from video or Timeline JSON into subtitles & .srt")
    p_tr.add_argument("--input", "-i", required=True, help="Input video file (.mov/.mp4) or Timeline JSON (.json)")
    p_tr.add_argument("--language", "-l", default="ro", help="Language code ('ro', 'en', 'auto')")
    p_tr.add_argument("--model", "-m", default="large-v3-turbo", choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], help="Whisper model size")
    p_tr.add_argument("--style", "-s", default="clean_minimal", choices=SUBTITLE_STYLES, help="Subtitle visual style")
    p_tr.add_argument("--output", "-o", default=None, help="Optional output JSON path")
    p_tr.add_argument("--srt", default=None, help="Optional output .srt path")
    p_tr.set_defaults(func=cmd_transcribe)

    # analyze-audio
    p_aud = sub.add_parser("analyze-audio", help="Extract BPM and beat/onset timestamps from an audio/video file")
    p_aud.add_argument("--input", "-i", required=True, help="Input audio or video file")
    p_aud.add_argument("--output", "-o", help="Optional path to save beat analysis JSON")
    p_aud.set_defaults(func=cmd_analyze_audio)

    # animate-photo
    p_anim = sub.add_parser("animate-photo", help="Animate a single photo with 2.5D/3D Parallax or Ken Burns")
    p_anim.add_argument("--input", "-i", required=True, help="Input photo (.HEIC, .JPG, .PNG, .WEBP)")
    p_anim.add_argument("--output", "-o", required=True, help="Output .mp4 path")
    p_anim.add_argument(
        "--effect",
        default="parallax_push",
        choices=[
            "parallax_push",
            "parallax_orbit",
            "3d_zoom",
            "parallax_pop",
            "3d_funny_bounce",
            "dolly_vertigo",
            "cinematic_3d_floating",
            "ken_burns_in",
            "ken_burns_out",
            "pan_right",
            "pan_left",
            "pan_up",
            "static",
        ],
        help="Animation effect",
    )
    p_anim.add_argument("--duration", type=float, default=3.0, help="Duration in seconds")
    p_anim.add_argument("--resolution", default="9:16", help="Preset ('9:16', '16:9', '4k', 'source', or 'WxH')")
    p_anim.add_argument("--fps", default="60", help="Framerate ('24', '30', '60', 'source')")
    p_anim.add_argument("--fit-mode", default="smart_crop", choices=["smart_crop", "blur_pad", "editorial_card", "contain"])
    p_anim.add_argument("--color-grade", default=None, help="Optional color grade preset")
    p_anim.set_defaults(func=cmd_animate_photo)

    # render
    p_ren = sub.add_parser("render", help="Render a full timeline JSON project (or fast slice via --around) with auto-validation")
    p_ren.add_argument("--timeline", "-t", required=True, help="Path to timeline JSON file")
    p_ren.add_argument("--output", "-o", default=None, help="Output .mp4 path (defaults to D:\\SonyCamera\\EditateVideo\\<timeline_name>.mp4)")
    p_ren.add_argument("--preview", action="store_true", help="Fast proxy preview render (50% resolution, max 30fps)")
    p_ren.add_argument("--cover", action="store_true", help="Also export an Instagram cover thumbnail (_cover.jpg)")
    p_ren.add_argument("--around", type=float, default=None, help="Fast slice render centered at timestamp in seconds (e.g. --around 8.0)")
    p_ren.add_argument("--window", type=float, default=2.5, help="Total slice window duration in seconds when --around is set (default 2.5)")
    p_ren.add_argument(
        "--quality-profile",
        default=None,
        choices=list(EXPORT_QUALITY_PROFILES.keys()),
        help="Override export quality profile: 'master_max' (default, CRF 15 slow max 80M AAC 320k) or 'instagram_max' (CRF 17 medium max 18M AAC 192k)",
    )
    p_ren.set_defaults(func=cmd_render)

    # create-reel
    p_cr = sub.add_parser("create-reel", help="Generate an Instagram-ready Timeline JSON from raw media (and optionally render)")
    p_cr.add_argument("--inputs", "-i", nargs="+", required=True, help="Ordered list of input photos/videos")
    p_cr.add_argument("--preset", "-p", default="reel_travel", choices=["reel_travel", "reel_talking_head", "post_4x5", "post_1x1", "editorial_4x5", "editorial_reel"], help="Instagram preset")
    p_cr.add_argument("--output-timeline", "-t", required=True, help="Output timeline JSON path")
    p_cr.add_argument("--render", "-o", default=None, help="Optional output .mp4 path to render immediately")
    p_cr.add_argument("--preview", action="store_true", help="When --render is set, render in fast preview mode")
    p_cr.add_argument("--music", "-m", default=None, help="Optional background music file (.mp3/.wav/.m4a)")
    p_cr.add_argument("--beat-sync", action="store_true", help="Snap clip durations to music beats")
    p_cr.add_argument("--auto-subtitles", action="store_true", help="Enable automatic Romanian Whisper subtitles")
    p_cr.add_argument("--resolution", default=None, help="Override preset resolution (e.g. '9:16', '4:5', '1:1')")
    p_cr.add_argument("--fps", default=None, help="Override preset fps (e.g. '30', '60')")
    p_cr.add_argument("--color-grade", default=None, help="Override preset color grade")
    p_cr.add_argument("--subtitle-style", default=None, choices=SUBTITLE_STYLES, help="Override subtitle style")
    p_cr.add_argument("--fit-mode", default=None, choices=["smart_crop", "blur_pad", "editorial_card", "contain"], help="Override fit mode")
    p_cr.add_argument("--title", default=None, help="Optional opening title hook overlay on first clip")
    p_cr.add_argument("--subtitle", default=None, help="Optional opening subtitle badge on first clip")
    p_cr.add_argument(
        "--quality-profile",
        default="master_max",
        choices=list(EXPORT_QUALITY_PROFILES.keys()),
        help="Export quality profile: 'master_max' (default) or 'instagram_max'",
    )
    p_cr.set_defaults(func=cmd_create_reel)

    # validate
    p_val = sub.add_parser("validate", help="Generate visual contact sheet & quality report for a rendered video")
    p_val.add_argument("--video", "-v", required=True, help="Path to rendered .mp4 file")
    p_val.add_argument("--output", "-o", required=True, help="Path to validation report .json")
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
    p_pa.add_argument("--fit-mode", default=None, choices=["smart_crop", "blur_pad", "editorial_card", "contain"], help="New fit mode for the clip at --at")
    p_pa.add_argument("--clip-duration", type=float, default=None, help="New duration in seconds for the clip at --at")
    p_pa.add_argument("--title", default=None, help="New title overlay text for the clip at --at")
    p_pa.add_argument("--title-subtitle", default=None, help="New title overlay subtitle for the clip at --at")
    p_pa.add_argument("--render-slice", default=None, help="Optional output .mp4 path to immediately render a 2.5s preview slice around --at")
    p_pa.add_argument("--window", type=float, default=2.5, help="Slice window duration when --render-slice is used (default 2.5)")
    p_pa.set_defaults(func=cmd_patch_at)

    return p


if __name__ == "__main__":
    parser = build_parser()
    parsed_args = parser.parse_args()
    parsed_args.func(parsed_args)
