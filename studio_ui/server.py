import os
import sys
import uuid
import time
import json
import hashlib
import asyncio
import subprocess
from aiohttp import web
import cv2

ROOT_DIR = r"D:\VideoAIEditingLocal"
SCRIPTS_DIR = os.path.join(ROOT_DIR, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from media_ingest import PHOTO_EXTS, VIDEO_EXTS, AUDIO_EXTS, inspect_media, load_photo_bgr, ingest_from_downloads
from transitions_and_fx import COLOR_GRADE_PRESETS, TITLE_STYLES, SUBTITLE_STYLES, init_amd_xdna2_npu
from audio_engine import snap_clips_to_beats
from video_studio_cli import (
    EXPORT_QUALITY_PROFILES,
    compute_timeline_spans,
    patch_timeline_at,
    export_instagram_cover,
)

UI_DIR = os.path.dirname(os.path.abspath(__file__))
if UI_DIR not in sys.path:
    sys.path.insert(0, UI_DIR)
import google_photos

INPUTS_DIR = os.path.join(ROOT_DIR, "inputs")
MUSIC_DIR = os.path.join(INPUTS_DIR, "music")
PROJECTS_DIR = os.path.join(ROOT_DIR, "projects")
EXPORTS_DIR = os.path.join(ROOT_DIR, "exports")
SONY_CAMERA_DIR = r"D:\SonyCamera"
SONY_EXPORTS_DIR = os.path.join(SONY_CAMERA_DIR, "EditateVideo")
THUMB_CACHE_DIR = os.path.join(ROOT_DIR, "models", "thumbs")
META_CACHE_PATH = os.path.join(ROOT_DIR, "models", "ui_media_meta_cache.json")

for d in (INPUTS_DIR, MUSIC_DIR, PROJECTS_DIR, EXPORTS_DIR, SONY_EXPORTS_DIR, THUMB_CACHE_DIR):
    os.makedirs(d, exist_ok=True)

RENDER_JOBS = {}

CLI_SCRIPT = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")

PHOTO_EFFECTS = [
    "parallax_push",
    "parallax_pop",
    "dolly_vertigo",
    "parallax_orbit",
    "cinematic_3d_floating",
    "3d_zoom",
    "3d_funny_bounce",
    "ken_burns_in",
    "ken_burns_out",
    "pan_right",
    "pan_left",
    "pan_up",
    "static",
]

TRANSITION_TYPES = [
    "subject_mask_wipe",
    "whip_pan_right",
    "whip_pan_left",
    "whip_pan_up",
    "whip_pan_down",
    "zoom_blur",
    "zoom_out",
    "spin_cw",
    "spin_ccw",
    "flash_white",
    "shake_impact",
    "film_roll_up",
    "film_roll_down",
    "split_slide",
    "focus_rack",
    "light_leak",
    "luma_fade",
    "glitch_rgb",
    "aligned_optical_flow",
    "crossfade",
]


def _load_meta_cache():
    if os.path.exists(META_CACHE_PATH):
        try:
            with open(META_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_meta_cache(cache):
    try:
        with open(META_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _inspect_cached_file(fpath, cache):
    fname = os.path.basename(fpath)
    mtime = os.path.getmtime(fpath)
    key = f"{os.path.abspath(fpath)}|{int(mtime)}"
    updated = False
    if key not in cache:
        try:
            cache[key] = inspect_media(fpath, detect_focus=True)
            updated = True
        except Exception as exc:
            cache[key] = {"path": fpath, "filename": fname, "error": str(exc)}
    info = dict(cache[key])
    info["path"] = fpath.replace("\\", "/")
    return info, updated


def get_cached_media_list():
    cache = _load_meta_cache()
    updated = False
    items = []
    if not os.path.exists(INPUTS_DIR):
        return items

    for fname in sorted(os.listdir(INPUTS_DIR)):
        fpath = os.path.join(INPUTS_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext not in PHOTO_EXTS and ext not in VIDEO_EXTS:
            continue
        info, chg = _inspect_cached_file(fpath, cache)
        updated = updated or chg
        items.append(info)

    if updated:
        _save_meta_cache(cache)
    return items


def get_temp_media_list(project_name=None):
    cache = _load_meta_cache()
    updated = False
    items = []
    for tf in google_photos.list_temp_files(project_name=project_name):
        fpath = tf["path"]
        ext = os.path.splitext(fpath)[1].lower()
        if ext not in PHOTO_EXTS and ext not in VIDEO_EXTS:
            continue
        if not os.path.exists(fpath):
            continue
        info, chg = _inspect_cached_file(fpath, cache)
        updated = updated or chg
        info["is_temp"] = True
        info["temp_project"] = tf.get("project", "")
        items.append(info)
    if updated:
        _save_meta_cache(cache)
    return items


def get_sony_camera_media():
    """Scans D:\\SonyCamera for Sony a6700 videos and edited JPG/HEIC photos (skips RAW .ARW & EditateVideo)."""
    cache = _load_meta_cache()
    updated = False
    items = []
    if not os.path.exists(SONY_CAMERA_DIR):
        return items

    skip_dirs = {"editatevideo", ".git", "__pycache__"}
    for root, dirs, files in os.walk(SONY_CAMERA_DIR):
        dirs[:] = [d for d in sorted(dirs, reverse=True) if d.lower() not in skip_dirs]
        rel_dir = os.path.relpath(root, SONY_CAMERA_DIR)
        folder_label = rel_dir.replace("\\", " / ") if rel_dir != "." else "SonyCamera"
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VIDEO_EXTS and ext not in PHOTO_EXTS:
                continue
            fpath = os.path.join(root, fname)
            info, chg = _inspect_cached_file(fpath, cache)
            updated = updated or chg
            info["source"] = "sony_camera"
            info["folder"] = folder_label
            info["mtime"] = os.path.getmtime(fpath)
            items.append(info)

    if updated:
        _save_meta_cache(cache)
    # Videos first (newest first), then edited photos
    items.sort(key=lambda x: (0 if x.get("media_type") == "video" else 1, -float(x.get("mtime", 0))))
    return items


def get_music_list():
    tracks = []
    for base_dir in (MUSIC_DIR, INPUTS_DIR):
        if not os.path.exists(base_dir):
            continue
        for fname in sorted(os.listdir(base_dir)):
            fpath = os.path.join(base_dir, fname)
            if not os.path.isfile(fpath):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in AUDIO_EXTS:
                tracks.append({
                    "filename": fname,
                    "path": fpath.replace("\\", "/"),
                    "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
                })
    return tracks


def list_projects():
    ignore = {"doctor_report.json", "inspect_meta.json", "test_inspect.json", "media_meta.json"}
    projects = []
    for fname in sorted(os.listdir(PROJECTS_DIR)):
        if not fname.endswith(".json") or fname in ignore or fname.endswith("_validation.json"):
            continue
        fpath = os.path.join(PROJECTS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "clips" in data:
                projects.append({
                    "name": os.path.splitext(fname)[0],
                    "filename": fname,
                    "path": fpath.replace("\\", "/"),
                    "resolution": data.get("resolution", "9:16"),
                    "fps": data.get("fps", 60),
                    "clip_count": len(data.get("clips", [])),
                    "mtime": os.path.getmtime(fpath),
                })
        except Exception:
            pass
    projects.sort(key=lambda x: x["mtime"], reverse=True)
    return projects


def _scan_exports_dir(directory, url_prefix, location_label, is_final_dir=False):
    exports = []
    if not os.path.exists(directory):
        return exports
    for fname in sorted(os.listdir(directory)):
        if not fname.lower().endswith(".mp4") or fname.endswith(".video_only.mp4"):
            continue
        fpath = os.path.join(directory, fname)
        stem = os.path.splitext(fname)[0]
        val_path = os.path.join(directory, f"{stem}_validation.json")
        sheet_name = f"{stem}_validation_contact_sheet.jpg"
        if not os.path.exists(os.path.join(directory, sheet_name)):
            alt_sheet = f"{stem}_contact_sheet.jpg"
            if os.path.exists(os.path.join(directory, alt_sheet)):
                sheet_name = alt_sheet
        cover_name = f"{stem}_cover.jpg"

        val_data = None
        if os.path.exists(val_path):
            try:
                with open(val_path, "r", encoding="utf-8") as f:
                    val_data = json.load(f)
            except Exception:
                pass

        mtime = os.path.getmtime(fpath)
        exports.append({
            "name": stem,
            "filename": fname,
            "full_path": fpath.replace("\\", "/"),
            "location": location_label,
            "is_final": is_final_dir,
            "video_url": f"{url_prefix}/{fname}?t={int(mtime)}",
            "contact_sheet_url": f"{url_prefix}/{sheet_name}?t={int(mtime)}" if os.path.exists(os.path.join(directory, sheet_name)) else None,
            "cover_url": f"{url_prefix}/{cover_name}?t={int(mtime)}" if os.path.exists(os.path.join(directory, cover_name)) else None,
            "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
            "mtime": mtime,
            "validation": val_data,
        })
    return exports


def list_exports():
    exports = _scan_exports_dir(SONY_EXPORTS_DIR, "/sony_exports", "D:/SonyCamera/EditateVideo", is_final_dir=True)
    exports += _scan_exports_dir(EXPORTS_DIR, "/exports", "Preview / Local", is_final_dir=False)
    exports.sort(key=lambda x: (0 if x.get("is_final") else 1, -float(x.get("mtime", 0))))
    return exports


async def handle_index(request):
    return web.FileResponse(os.path.join(UI_DIR, "index.html"))


async def handle_state(request):
    npu = init_amd_xdna2_npu()
    payload = {
        "hardware": {
            "cpu": "AMD Ryzen AI 7 350 (Zen 5)",
            "gpu": "AMD Radeon 860M (DirectML + OpenCL)",
            "npu": npu.get("device_name", "AMD XDNA 2 NPU"),
            "npu_ready": npu.get("xrt_context_ready", False),
            "encoder": "h264_amf (AMD VCN 4.0)",
        },
        "catalog": {
            "effects": PHOTO_EFFECTS,
            "transitions": TRANSITION_TYPES,
            "color_grades": COLOR_GRADE_PRESETS,
            "title_styles": TITLE_STYLES,
            "subtitle_styles": SUBTITLE_STYLES,
            "fit_modes": ["smart_crop", "blur_pad", "contain"],
            "resolutions": ["9:16", "4:5", "1:1", "9:16_4k", "16:9", "4k", "source"],
            "export_quality_profiles": EXPORT_QUALITY_PROFILES,
        },
        "sony_media": get_sony_camera_media(),
        "sony_export_dir": SONY_EXPORTS_DIR.replace("\\", "/"),
        "inputs": get_cached_media_list(),
        "temp_media": get_temp_media_list(),
        "music_files": get_music_list(),
        "projects": list_projects(),
        "exports": list_exports(),
    }
    return web.json_response(payload)


async def handle_sony_media(request):
    return web.json_response({
        "status": "ok",
        "sony_media": get_sony_camera_media(),
        "sony_export_dir": SONY_EXPORTS_DIR.replace("\\", "/"),
    })


async def handle_ingest_downloads(request):
    body = {}
    if request.can_read_body:
        try:
            body = await request.json()
        except Exception:
            body = {}
    project_name = str((body or {}).get("project", "")).strip() or "default"
    target_mode = str((body or {}).get("target", "temp")).strip().lower()
    dest_dir = google_photos.get_project_temp_dir(project_name) if target_mode == "temp" else INPUTS_DIR

    res = await asyncio.to_thread(ingest_from_downloads, inputs_dir=dest_dir)
    cache = _load_meta_cache()
    updated = False
    imported_items = []
    for fp in res.get("files", []):
        if os.path.exists(fp):
            info, chg = _inspect_cached_file(fp, cache)
            updated = updated or chg
            info["is_temp"] = (target_mode == "temp")
            imported_items.append(info)
    if updated:
        _save_meta_cache(cache)

    return web.json_response({
        "status": "ok",
        "target": target_mode,
        "ingest": res,
        "report": res,
        "imported_items": imported_items,
        "inputs": get_cached_media_list(),
        "temp_media": get_temp_media_list(),
    })


async def handle_transcribe(request):
    body = await request.json()
    name = str(body.get("name", "studio_project")).strip() or "studio_project"
    timeline = body.get("timeline")
    style = str(body.get("style", "instagram_clean"))

    proj_path = os.path.join(PROJECTS_DIR, f"{name}.json")
    if timeline is not None:
        with open(proj_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)

    cmd = [sys.executable, CLI_SCRIPT, "transcribe", "--input", proj_path, "--language", "ro", "--style", style]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    stdout_s = stdout_b.decode("utf-8", errors="replace")
    stderr_s = stderr_b.decode("utf-8", errors="replace")

    if proc.returncode != 0:
        return web.json_response({"status": "error", "message": stderr_s or stdout_s}, status=500)

    with open(proj_path, "r", encoding="utf-8") as f:
        updated_tl = json.load(f)
    return web.json_response({
        "status": "ok",
        "timeline": updated_tl,
        "cue_count": len(updated_tl.get("subtitles", [])),
    })


async def handle_media_thumb(request):
    rel_or_abs = request.query.get("path", "")
    full_res = request.query.get("full", "0") == "1"
    if not rel_or_abs or not os.path.exists(rel_or_abs):
        return web.Response(status=404, text="File not found")

    max_dim = 1080 if full_res else 420
    h_key = hashlib.md5(f"{os.path.abspath(rel_or_abs)}_{os.path.getmtime(rel_or_abs)}_{max_dim}".encode()).hexdigest()[:14]
    thumb_path = os.path.join(THUMB_CACHE_DIR, f"th_{h_key}.jpg")

    if not os.path.exists(thumb_path):
        ext = os.path.splitext(rel_or_abs)[1].lower()
        if ext in PHOTO_EXTS:
            img_bgr = load_photo_bgr(rel_or_abs)
        else:
            cap = cv2.VideoCapture(rel_or_abs)
            ok, img_bgr = cap.read()
            cap.release()
            if not ok or img_bgr is None:
                return web.Response(status=500, text="Could not decode video frame")

        h, w = img_bgr.shape[:2]
        scale = min(max_dim / float(max(h, w, 1)), 1.0)
        nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(thumb_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    return web.FileResponse(thumb_path)


async def handle_get_project(request):
    name = request.query.get("name", "")
    if not name.endswith(".json"):
        name += ".json"
    fpath = os.path.join(PROJECTS_DIR, os.path.basename(name))
    if not os.path.exists(fpath):
        return web.json_response({"error": f"Project {name} not found"}, status=404)
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return web.json_response({"name": os.path.splitext(os.path.basename(name))[0], "timeline": data})


def _build_llm_context_payload(name, fpath, tl, playhead_sec=None):
    clip_map, trans_map, total_dur = compute_timeline_spans(tl)
    active_clip = None
    if playhead_sec is not None and clip_map:
        active_clip = next((c["index"] for c in clip_map if c["start_sec"] <= playhead_sec <= c["end_sec"]), clip_map[-1]["index"])

    return {
        "project": name,
        "timeline_path": fpath.replace("\\", "/"),
        "playhead_sec": playhead_sec,
        "selected_clip_at_playhead": active_clip,
        "resolution": tl.get("resolution", "9:16"),
        "fps": tl.get("fps", 60),
        "total_duration_sec": total_dur,
        "color_grade": tl.get("color_grade", "none"),
        "subtitle_style": tl.get("subtitle_style", "editorial_warm"),
        "handle": tl.get("handle", "@alexandra.maria.muresan"),
        "audio": tl.get("audio"),
        "clips": clip_map,
        "transitions": trans_map,
        "subtitles": tl.get("subtitles", []),
        "temp_media": get_temp_media_list(project_name=name),
        "available_effects": PHOTO_EFFECTS,
        "available_transitions": TRANSITION_TYPES,
        "available_subtitle_styles": SUBTITLE_STYLES,
        "available_color_grades": COLOR_GRADE_PRESETS,
        "llm_edit_endpoint": "POST /api/project/llm_edit",
        "cli_quick_commands": {
            "patch_at_example": f"patch-at --timeline \"{fpath}\" --at {playhead_sec if playhead_sec is not None else '<sec>'} --transition whip_pan_right --render-slice \"D:/VideoAIEditingLocal/exports/{name}_slice.mp4\"",
            "slice_render_example": f"render --timeline \"{fpath}\" --around {playhead_sec if playhead_sec is not None else '<sec>'} --window 2.5 --preview --output \"D:/VideoAIEditingLocal/exports/{name}_slice.mp4\"",
            "inspect_window_example": f"inspect-window --video \"D:/VideoAIEditingLocal/exports/{name}.mp4\" --at {playhead_sec if playhead_sec is not None else '<sec>'} --span 1.6",
        },
    }


async def handle_llm_context(request):
    """Returns a compact, timestamp-indexed JSON summary of a project so an LLM can make
    surgical edits (e.g., change transition at 8.0s or subtitle at 15.0s) without guessing."""
    name = os.path.splitext(os.path.basename(request.query.get("name", "studio_project")))[0]
    fpath = os.path.join(PROJECTS_DIR, f"{name}.json")
    if not os.path.exists(fpath):
        return web.json_response({"error": f"Project {name} not found"}, status=404)
    with open(fpath, "r", encoding="utf-8") as f:
        tl = json.load(f)

    playhead_q = request.query.get("playhead_sec")
    playhead_sec = round(float(playhead_q), 2) if playhead_q not in (None, "") else None
    return web.json_response(_build_llm_context_payload(name, fpath, tl, playhead_sec=playhead_sec))


def _apply_editorial_preset_dict(tl, preset_name):
    tl["color_grade"] = "editorial_warm_clean"
    tl["subtitle_style"] = "editorial_warm"
    tl["subtitle_position"] = "bottom"
    tl["handle"] = "@alexandra.maria.muresan"
    if preset_name == "editorial_4x5":
        tl["resolution"] = "4:5"
        tl["fps"] = 30
    elif preset_name == "editorial_reel":
        tl["resolution"] = "9:16"
        tl["fps"] = 60

    soft_trans = [
        {"type": "luma_fade", "duration_sec": 0.50},
        {"type": "crossfade", "duration_sec": 0.50},
        {"type": "light_leak", "duration_sec": 0.55},
    ]
    is_4x5 = str(tl.get("resolution", "")).startswith("4:5")
    clips = tl.get("clips") or []
    for i, c in enumerate(clips):
        ext = os.path.splitext(c.get("path", ""))[1].lower()
        if ext in PHOTO_EXTS:
            c["effect"] = ("ken_burns_in" if i % 2 == 0 else "ken_burns_out") if is_4x5 else ("parallax_push" if i % 2 == 0 else "ken_burns_in")
        if is_4x5:
            c["fit_mode"] = "editorial_card"
        if isinstance(c.get("title_overlay"), dict) and c["title_overlay"].get("text"):
            c["title_overlay"]["style"] = "editorial_serif"
            c["title_overlay"]["handle"] = "@alexandra.maria.muresan"
        if i < len(clips) - 1:
            c["transition_to_next"] = dict(soft_trans[i % len(soft_trans)])


async def handle_llm_edit(request):
    """Unified semantic edit endpoint designed for LLM agents (Gemini 4 Hydrogen, etc.).
    Allows reordering clips, updating transitions/animations, setting Romanian subtitles,
    applying editorial presets, and patching timestamps in one atomic call."""
    body = await request.json()
    name = os.path.splitext(os.path.basename(str(body.get("name", "studio_project")).strip() or "studio_project"))[0]
    fpath = os.path.join(PROJECTS_DIR, f"{name}.json")
    if not os.path.exists(fpath):
        return web.json_response({"error": f"Project {name} not found"}, status=404)
    with open(fpath, "r", encoding="utf-8") as f:
        tl = json.load(f)

    changes = []
    if body.get("resolution"):
        tl["resolution"] = str(body["resolution"])
        changes.append(f"resolution={tl['resolution']}")
    if body.get("fps") is not None:
        tl["fps"] = int(body["fps"])
        changes.append(f"fps={tl['fps']}")
    if body.get("color_grade") is not None:
        if body["color_grade"] == "none":
            tl.pop("color_grade", None)
        else:
            tl["color_grade"] = str(body["color_grade"])
        changes.append(f"color_grade={body['color_grade']}")
    if body.get("subtitle_style"):
        tl["subtitle_style"] = str(body["subtitle_style"])
        changes.append(f"subtitle_style={tl['subtitle_style']}")

    clips = tl.setdefault("clips", [])

    # Add new clips (paths or dicts)
    if isinstance(body.get("add_clips"), list):
        for item in body["add_clips"]:
            if isinstance(item, str):
                p = item
                ext = os.path.splitext(p)[1].lower()
                is_vid = ext in VIDEO_EXTS
                item_obj = {
                    "path": p.replace("\\", "/"),
                    "duration_sec": 4.0 if is_vid else 2.2,
                    "effect": "none" if is_vid else "ken_burns_in",
                    "fit_mode": "editorial_card" if str(tl.get("resolution", "")).startswith("4:5") else "smart_crop",
                    "focus_xy": "auto",
                }
            elif isinstance(item, dict) and item.get("path"):
                item_obj = dict(item)
                item_obj["path"] = str(item_obj["path"]).replace("\\", "/")
            else:
                continue
            if clips and not clips[-1].get("transition_to_next"):
                clips[-1]["transition_to_next"] = {"type": "luma_fade", "duration_sec": 0.45}
            clips.append(item_obj)
            changes.append(f"added:{os.path.basename(item_obj['path'])}")

    # Remove clips by 0-based indices
    if isinstance(body.get("remove_clip_indices"), list):
        rem_set = {int(i) for i in body["remove_clip_indices"] if isinstance(i, (int, float))}
        if rem_set:
            tl["clips"] = [c for idx, c in enumerate(clips) if idx not in rem_set]
            clips = tl["clips"]
            changes.append(f"removed_indices={sorted(rem_set)}")

    # Reorder clips by 0-based index permutation
    if isinstance(body.get("reorder_clips"), list) and len(body["reorder_clips"]) == len(clips):
        order = [int(i) for i in body["reorder_clips"]]
        if sorted(order) == list(range(len(clips))):
            tl["clips"] = [clips[i] for i in order]
            clips = tl["clips"]
            changes.append(f"reordered={order}")

    # Direct clip patches by index
    if isinstance(body.get("patch_clips"), list):
        for pc in body["patch_clips"]:
            if not isinstance(pc, dict) or pc.get("index") is None:
                continue
            idx = int(pc["index"])
            if not (0 <= idx < len(clips)):
                continue
            for k in ("duration_sec", "start_sec", "effect", "fit_mode", "subtitle_text", "volume", "focus_xy", "title_overlay", "transition_to_next"):
                if k in pc:
                    if pc[k] is None:
                        clips[idx].pop(k, None)
                    else:
                        clips[idx][k] = pc[k]
            changes.append(f"patched_clip[{idx}]")

    # Timestamp-based semantic patches
    patch_at_list = body.get("patch_at")
    if isinstance(patch_at_list, dict):
        patch_at_list = [patch_at_list]
    if isinstance(patch_at_list, list):
        for pa in patch_at_list:
            if not isinstance(pa, dict):
                continue
            res = patch_timeline_at(
                tl,
                at_sec=float(pa.get("at_sec", 0.0)),
                transition=pa.get("transition"),
                transition_duration=pa.get("transition_duration"),
                subtitle=pa.get("subtitle"),
                effect=pa.get("effect"),
                fit_mode=pa.get("fit_mode"),
                clip_duration=pa.get("clip_duration"),
                title=pa.get("title"),
                title_subtitle=pa.get("title_subtitle"),
            )
            tl = res["timeline"]
            clips = tl.get("clips", [])
            changes.extend(res.get("changes", []))

    if isinstance(body.get("subtitles"), list):
        tl["subtitles"] = body["subtitles"]
        changes.append(f"subtitles_count={len(tl['subtitles'])}")

    if isinstance(body.get("audio"), dict):
        tl["audio"] = body["audio"]
        changes.append("audio_updated")

    if body.get("preset"):
        _apply_editorial_preset_dict(tl, str(body["preset"]))
        changes.append(f"preset={body['preset']}")

    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(tl, f, indent=2, ensure_ascii=False)

    playhead_sec = float(body["playhead_sec"]) if body.get("playhead_sec") is not None else None
    return web.json_response({
        "status": "ok",
        "changes": changes,
        "context": _build_llm_context_payload(name, fpath, tl, playhead_sec=playhead_sec),
    })


async def handle_patch_at(request):
    """Applies a semantic edit at timestamp `at_sec` directly onto a saved timeline JSON."""
    body = await request.json()
    name = os.path.splitext(os.path.basename(str(body.get("name", "studio_project")).strip() or "studio_project"))[0]
    fpath = os.path.join(PROJECTS_DIR, f"{name}.json")
    if not os.path.exists(fpath):
        return web.json_response({"error": f"Project {name} not found"}, status=404)
    with open(fpath, "r", encoding="utf-8") as f:
        tl = json.load(f)

    try:
        res = patch_timeline_at(
            tl,
            at_sec=float(body.get("at_sec", 0.0)),
            transition=body.get("transition"),
            transition_duration=body.get("transition_duration"),
            subtitle=body.get("subtitle"),
            effect=body.get("effect"),
            fit_mode=body.get("fit_mode"),
            clip_duration=body.get("clip_duration"),
            title=body.get("title"),
            title_subtitle=body.get("title_subtitle"),
        )
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)

    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(res["timeline"], f, indent=2, ensure_ascii=False)
    return web.json_response(res)


async def handle_project_watch(request):
    """Lightweight mtime probe so the Web Studio UI hot-reloads whenever an AI updates a project or export."""
    name = os.path.splitext(os.path.basename(request.query.get("name", "studio_project")))[0]
    fpath = os.path.join(PROJECTS_DIR, f"{name}.json")
    proj_mtime = os.path.getmtime(fpath) if os.path.exists(fpath) else 0.0
    exp_mtimes = {}
    for base_d in (SONY_EXPORTS_DIR, EXPORTS_DIR):
        for cand in (f"{name}.mp4", f"{name}_preview.mp4", f"{name}_slice.mp4"):
            ep = os.path.join(base_d, cand)
            if os.path.exists(ep) and cand not in exp_mtimes:
                exp_mtimes[cand] = round(os.path.getmtime(ep), 3)
    return web.json_response({
        "name": name,
        "project_mtime": round(proj_mtime, 3),
        "export_mtimes": exp_mtimes,
    })


async def handle_gphotos_status(request):
    return web.json_response(google_photos.get_status())


async def handle_gphotos_client_secrets(request):
    body = await request.json()
    raw = body.get("client_secrets")
    from_dl = body.get("from_downloads_path")
    if not raw and from_dl:
        dl_root = os.path.abspath(os.path.join(os.path.expanduser("~"), "Downloads"))
        cand = os.path.abspath(str(from_dl))
        if not cand.startswith(dl_root + os.sep) or not os.path.isfile(cand):
            return web.json_response({"status": "error", "message": "Cale invalidă în Downloads."}, status=400)
        with open(cand, "r", encoding="utf-8") as f:
            raw = f.read()
    if not raw:
        return web.json_response({"status": "error", "message": "Lipsește JSON-ul client_secrets."}, status=400)
    try:
        path = google_photos.save_client_secrets(raw)
        return web.json_response({"status": "ok", "path": path.replace("\\", "/"), **google_photos.get_status()})
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_gphotos_oauth_start(request):
    try:
        scheme = request.scheme or "http"
        host = request.host or "127.0.0.1:8765"
        if host.startswith("0.0.0.0"):
            host = host.replace("0.0.0.0", "127.0.0.1", 1)
        redirect_uri = f"{scheme}://{host}/api/google_photos/oauth/callback"
        auth_url, state = google_photos.start_oauth_flow(redirect_uri)
        return web.json_response({"status": "ok", "auth_url": auth_url, "state": state, "redirect_uri": redirect_uri})
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_gphotos_oauth_callback(request):
    err = request.query.get("error")
    if err:
        return web.Response(
            text=f"<html><body style='font-family:Segoe UI,sans-serif;padding:32px;background:#F5F2EB;color:#231F1D'><h2>Conectare anulată</h2><p>{err}</p></body></html>",
            content_type="text/html",
            status=400,
        )
    code = request.query.get("code", "")
    state = request.query.get("state", "")
    try:
        await asyncio.to_thread(google_photos.complete_oauth_callback, code, state)
        return web.Response(
            text=(
                "<html><body style='font-family:Georgia,serif;padding:40px;background:#F5F2EB;color:#231F1D;text-align:center'>"
                "<h2>✅ Google Photos conectat cu succes!</h2>"
                "<p style='font-family:Segoe UI,sans-serif;color:#5C4033'>Poți închide această fereastră și reveni în Editorial Video Studio.</p>"
                "<script>if(window.opener){try{window.opener.postMessage({type:'gphotos_connected'},'*');}catch(e){}} setTimeout(()=>window.close(),1200);</script>"
                "</body></html>"
            ),
            content_type="text/html",
        )
    except Exception as exc:
        return web.Response(
            text=f"<html><body style='font-family:Segoe UI,sans-serif;padding:32px;background:#F5F2EB;color:#231F1D'><h2>Eroare conectare Google Photos</h2><pre>{exc}</pre></body></html>",
            content_type="text/html",
            status=500,
        )


async def handle_gphotos_picker_start(request):
    try:
        data = await asyncio.to_thread(google_photos.create_picker_session)
        return web.json_response({"status": "ok", **data})
    except PermissionError as exc:
        return web.json_response({"status": "auth_required", "message": str(exc)}, status=401)
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_gphotos_picker_poll(request):
    session_id = request.query.get("session_id", "").strip()
    project_name = os.path.splitext(os.path.basename(request.query.get("project", "default")))[0] or "default"
    if not session_id:
        return web.json_response({"status": "error", "message": "session_id lipsă"}, status=400)
    try:
        sess = await asyncio.to_thread(google_photos.get_picker_session, session_id)
        if not sess.get("mediaItemsSet"):
            return web.json_response({"status": "waiting", "media_items_set": False})
        items = await asyncio.to_thread(google_photos.import_picker_session_items, session_id, project_name)
        enriched = []
        for it in items:
            meta = await asyncio.to_thread(inspect_media, it["path"], detect_focus=True)
            it["media_type"] = meta.get("media_type", it["type"])
            it["duration_sec"] = meta.get("duration_sec", 2.4)
            it["auto_focus_xy"] = meta.get("auto_focus_xy", "auto")
            it["aspect_ratio"] = meta.get("aspect_ratio", 1.0)
            enriched.append(it)
        return web.json_response({
            "status": "ready",
            "media_items_set": True,
            "items": enriched,
            "temp_files_count": len(google_photos.list_temp_files()),
        })
    except PermissionError as exc:
        return web.json_response({"status": "auth_required", "message": str(exc)}, status=401)
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_gphotos_upload_back(request):
    body = await request.json()
    export_name = str(body.get("export_name", "")).strip()
    project_name = os.path.splitext(os.path.basename(str(body.get("project", "")).strip()))[0]
    include_cover = bool(body.get("include_cover", True))
    cleanup_temp = bool(body.get("cleanup_temp", True))
    album_title = str(body.get("album_title", "Editorial Studio Exports")).strip() or "Editorial Studio Exports"
    description = str(body.get("description", "Montaj creat local în Editorial Video Studio")).strip()

    mp4_path = None
    if export_name:
        base_fname = os.path.basename(export_name)
        for cand_dir in (SONY_EXPORTS_DIR, EXPORTS_DIR):
            cand = os.path.join(cand_dir, base_fname)
            if os.path.exists(cand):
                mp4_path = cand
                break
    if not mp4_path or not os.path.exists(mp4_path):
        return web.json_response({"status": "error", "message": "Fișierul exportat nu a fost găsit."}, status=404)

    try:
        up_video = await asyncio.to_thread(
            google_photos.upload_media_to_google_photos,
            mp4_path,
            description=description,
            album_title=album_title,
        )
        uploaded = [up_video]
        if include_cover:
            stem = os.path.splitext(os.path.basename(mp4_path))[0]
            cov_path = os.path.join(os.path.dirname(mp4_path), f"{stem}_cover.jpg")
            if os.path.exists(cov_path):
                up_cov = await asyncio.to_thread(
                    google_photos.upload_media_to_google_photos,
                    cov_path,
                    description=f"Cover • {description}",
                    album_title=album_title,
                )
                uploaded.append(up_cov)

        cleanup_res = {"removed_count": 0}
        if cleanup_temp:
            cleanup_res = google_photos.cleanup_temp_files(project_name or None)

        return web.json_response({
            "status": "ok",
            "uploaded": uploaded,
            "album_title": album_title,
            "cleanup": cleanup_res,
            "temp_files_count": len(google_photos.list_temp_files()),
            "temp_media": get_temp_media_list(),
        })
    except PermissionError as exc:
        return web.json_response({"status": "auth_required", "message": str(exc)}, status=401)
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_gphotos_cleanup_temp(request):
    body = await request.json() if request.can_read_body else {}
    proj = os.path.splitext(os.path.basename(str((body or {}).get("project", "")).strip()))[0] or None
    res = google_photos.cleanup_temp_files(proj)
    return web.json_response({
        "status": "ok",
        **res,
        "temp_files_count": len(google_photos.list_temp_files()),
        "temp_media": get_temp_media_list(),
    })


async def handle_save_project(request):
    body = await request.json()
    name = str(body.get("name", "studio_project")).strip()
    if not name:
        name = "studio_project"
    if not name.endswith(".json"):
        name_file = name + ".json"
    else:
        name_file = name
        name = os.path.splitext(name)[0]

    timeline = body.get("timeline", {})
    fpath = os.path.join(PROJECTS_DIR, os.path.basename(name_file))
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
    return web.json_response({"status": "saved", "name": name, "path": fpath.replace("\\", "/")})


async def handle_new_project(request):
    body = await request.json()
    raw_name = str(body.get("name", "")).strip()
    safe_name = "".join(c for c in raw_name if c.isalnum() or c in ("-", "_", ".")).strip("._")
    if not safe_name:
        safe_name = f"reel_{int(time.time())}"
    resolution = str(body.get("resolution", "9:16"))
    fps = int(body.get("fps", 25))

    timeline = {
        "resolution": resolution,
        "fps": fps,
        "export_quality": "master_max",
        "crf": 15,
        "preset": "slow",
        "encoder": "libx264",
        "color_grade": "none",
        "subtitle_style": "instagram_clean",
        "subtitle_position": "bottom",
        "enable_transition_sfx": True,
        "sfx_volume": 0.36,
        "loudnorm": True,
        "export_cover": True,
        "clips": [],
    }
    fpath = os.path.join(PROJECTS_DIR, f"{safe_name}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
    return web.json_response({"status": "created", "name": safe_name, "timeline": timeline, "projects": list_projects()})


async def handle_delete_project(request):
    name = os.path.splitext(os.path.basename(request.query.get("name", "")))[0]
    if not name:
        return web.json_response({"status": "error", "message": "Missing project name"}, status=400)
    fpath = os.path.join(PROJECTS_DIR, f"{name}.json")
    if os.path.exists(fpath):
        os.remove(fpath)
    return web.json_response({"status": "deleted", "name": name, "projects": list_projects()})


async def handle_upload(request):
    target_mode = request.query.get("target", "temp").strip().lower()
    project_name = request.query.get("project", "default").strip() or "default"
    media_dest_dir = google_photos.get_project_temp_dir(project_name) if target_mode == "temp" else INPUTS_DIR

    reader = await request.multipart()
    uploaded_media = []
    uploaded_music = []
    while True:
        part = await reader.next()
        if part is None:
            break
        if not part.filename:
            continue
        fname = os.path.basename(part.filename)
        ext = os.path.splitext(fname)[1].lower()
        if ext in AUDIO_EXTS:
            dest_dir = MUSIC_DIR
            bucket = uploaded_music
        elif ext in PHOTO_EXTS or ext in VIDEO_EXTS:
            dest_dir = media_dest_dir
            bucket = uploaded_media
        else:
            continue
        dest_path = os.path.join(dest_dir, fname)
        with open(dest_path, "wb") as f:
            while True:
                chunk = await part.read_chunk(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        bucket.append(dest_path.replace("\\", "/"))

    cache = _load_meta_cache()
    updated = False
    uploaded_items = []
    for fp in uploaded_media:
        info, chg = _inspect_cached_file(fp, cache)
        updated = updated or chg
        info["is_temp"] = (target_mode == "temp")
        uploaded_items.append(info)
    if updated:
        _save_meta_cache(cache)

    return web.json_response({
        "status": "ok",
        "target": target_mode,
        "uploaded_media": uploaded_media,
        "uploaded_items": uploaded_items,
        "uploaded_music": uploaded_music,
        "inputs": get_cached_media_list(),
        "temp_media": get_temp_media_list(),
        "music_files": get_music_list(),
    })


async def handle_beat_sync(request):
    body = await request.json()
    timeline = body.get("timeline") or {}
    audio_cfg = timeline.get("audio") or {}
    music_path = body.get("music_path") or audio_cfg.get("path")
    if not music_path or not os.path.exists(music_path):
        return web.json_response({"status": "error", "message": "Selectează o piesă audio validă pentru Beat Sync."}, status=400)

    clips = timeline.get("clips") or []
    if not clips:
        return web.json_response({"status": "error", "message": "Storyboard-ul nu are cadre."}, status=400)

    loop = asyncio.get_running_loop()
    updated_clips, beat_info = await loop.run_in_executor(
        None,
        lambda: snap_clips_to_beats(clips, music_path, audio_start_sec=float(audio_cfg.get("start_sec", 0.0))),
    )
    timeline["clips"] = updated_clips
    timeline["beat_sync"] = True
    return web.json_response({
        "status": "ok",
        "timeline": timeline,
        "beat_info": beat_info,
    })


async def _run_render_job(job_id, cmd, out_stem, out_mp4, url_prefix="/exports"):
    job = RENDER_JOBS[job_id]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def _read_stderr():
            err_lines = []
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace").strip()
                if s.startswith("PROGRESS:"):
                    try:
                        p = json.loads(s[len("PROGRESS:"):])
                        job["phase"] = p.get("phase", job["phase"])
                        job["pct"] = p.get("pct", job["pct"])
                        job["detail"] = p.get("detail", job["detail"])
                    except Exception:
                        pass
                else:
                    err_lines.append(s)
            return "\n".join(err_lines)

        stdout_task = asyncio.create_task(proc.stdout.read())
        stderr_task = asyncio.create_task(_read_stderr())
        stdout_b = await stdout_task
        stderr_s = await stderr_task
        await proc.wait()

        stdout_s = stdout_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            job["status"] = "error"
            job["message"] = stderr_s or stdout_s
            return

        json_start = stdout_s.find("{")
        summary = {}
        if json_start >= 0:
            try:
                summary = json.loads(stdout_s[json_start:])
            except Exception:
                summary = {"raw_output": stdout_s}

        job["status"] = "ok"
        job["pct"] = 100
        job["phase"] = "done"
        job["export_name"] = out_stem
        job["output_path"] = out_mp4.replace("\\", "/")
        job["video_url"] = f"{url_prefix}/{out_stem}.mp4?t={int(os.path.getmtime(out_mp4))}"
        job["summary"] = summary
        job["exports"] = list_exports()
    except Exception as exc:
        job["status"] = "error"
        job["message"] = str(exc)


async def handle_render(request):
    body = await request.json()
    name = str(body.get("name", "studio_project")).strip() or "studio_project"
    timeline = body.get("timeline")
    preview = bool(body.get("preview", False))
    around_sec = body.get("around_sec", None)
    window_sec = body.get("window_sec", 2.5)
    is_slice = around_sec is not None and str(around_sec).strip() != ""
    sync_mode = request.query.get("sync", "0") == "1"

    proj_path = os.path.join(PROJECTS_DIR, f"{name}.json")
    if timeline is not None:
        with open(proj_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)

    if is_slice:
        out_stem = f"{name}_slice"
        out_dir = EXPORTS_DIR
        url_prefix = "/exports"
    elif preview:
        out_stem = f"{name}_preview"
        out_dir = EXPORTS_DIR
        url_prefix = "/exports"
    else:
        # All final full-quality exports go directly into D:\SonyCamera\EditateVideo
        out_stem = name
        out_dir = SONY_EXPORTS_DIR
        url_prefix = "/sony_exports"
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, f"{out_stem}.mp4")

    cmd = [sys.executable, CLI_SCRIPT, "render", "--timeline", proj_path, "--output", out_mp4]
    quality_profile = body.get("export_quality") or body.get("quality_profile")
    if quality_profile in EXPORT_QUALITY_PROFILES:
        cmd += ["--quality-profile", str(quality_profile)]
    if is_slice:
        cmd += ["--around", str(float(around_sec)), "--window", str(float(window_sec or 2.5))]
    else:
        cmd.append("--cover")
    if preview:
        cmd.append("--preview")

    job_id = uuid.uuid4().hex[:10]
    if len(RENDER_JOBS) > 20:
        # Prune oldest completed jobs so memory stays bounded
        done_ids = [k for k, v in RENDER_JOBS.items() if v.get("status") != "running"]
        for k in done_ids[:-10]:
            RENDER_JOBS.pop(k, None)
    RENDER_JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "is_slice": is_slice,
        "around_sec": float(around_sec) if is_slice else None,
        "output_path": out_mp4.replace("\\", "/"),
        "pct": 1,
        "phase": "starting",
        "detail": f"Pornire randare zonă ({float(around_sec):.1f}s)..." if is_slice else (
            "Pornire preview rapid..." if preview else f"Pornire export Full Quality → D:/SonyCamera/EditateVideo/{out_stem}.mp4"
        ),
        "started_at": time.time(),
    }

    if sync_mode:
        await _run_render_job(job_id, cmd, out_stem, out_mp4, url_prefix=url_prefix)
        job = RENDER_JOBS[job_id]
        status_code = 200 if job["status"] == "ok" else 500
        return web.json_response(job, status=status_code)

    asyncio.create_task(_run_render_job(job_id, cmd, out_stem, out_mp4, url_prefix=url_prefix))
    return web.json_response({"status": "started", "job_id": job_id, "is_slice": is_slice, "output_path": out_mp4.replace("\\", "/")})


async def handle_inspect_window(request):
    body = await request.json()
    name = str(body.get("name", "")).strip()
    video_ref = str(body.get("video_path", "")).strip()
    at_sec = float(body.get("at_sec", 0.0))
    span_sec = float(body.get("span_sec", 1.6))
    frames = int(body.get("frames", 8))

    video_file = None
    if video_ref:
        clean_ref = video_ref.split("?")[0]
        if clean_ref.startswith("/exports/"):
            candidate = os.path.join(EXPORTS_DIR, os.path.basename(clean_ref))
            if os.path.exists(candidate):
                video_file = candidate
        elif os.path.exists(clean_ref):
            video_file = clean_ref

    if not video_file and name:
        for cand_name in (f"{name}.mp4", f"{name}_preview.mp4", f"{name}_slice.mp4"):
            cand = os.path.join(EXPORTS_DIR, cand_name)
            if os.path.exists(cand):
                video_file = cand
                break

    if not video_file or not os.path.exists(video_file):
        return web.json_response(
            {"status": "error", "message": "Nu există încă un video randat de inspectat. Rulează mai întâi Preview/Randare."},
            status=404,
        )

    strip_fname = f"win_{uuid.uuid4().hex[:8]}_{at_sec:.2f}s.jpg"
    strip_out = os.path.join(THUMB_CACHE_DIR, strip_fname)
    cmd = [
        sys.executable, CLI_SCRIPT, "inspect-window",
        "--video", video_file,
        "--at", f"{at_sec:.3f}",
        "--span", f"{span_sec:.3f}",
        "--frames", str(frames),
        "--output", strip_out,
    ]
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout_b, stderr_b = await proc.communicate()
    stdout_s = stdout_b.decode("utf-8", errors="replace")
    stderr_s = stderr_b.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        return web.json_response({"status": "error", "message": stderr_s or stdout_s}, status=500)

    json_start = stdout_s.find("{")
    data = json.loads(stdout_s[json_start:]) if json_start >= 0 else {"status": "ok"}
    data["strip_url"] = f"/thumbs/{strip_fname}?t={int(time.time())}"
    return web.json_response(data)


async def handle_render_status(request):
    job_id = request.query.get("job_id", "")
    job = RENDER_JOBS.get(job_id)
    if not job:
        return web.json_response({"status": "error", "message": "Job not found"}, status=404)
    return web.json_response(job)


async def handle_generate_cover(request):
    """Generates <export_stem>_cover.jpg instantaneously from any existing rendered MP4."""
    body = await request.json()
    name = os.path.splitext(os.path.basename(str(body.get("name", "")).strip()))[0]
    video_ref = str(body.get("video_path", "")).strip()
    at_sec = body.get("at_sec")
    cover_title = body.get("cover_title")

    video_file = None
    if video_ref:
        clean_ref = video_ref.split("?")[0]
        if clean_ref.startswith("/sony_exports/"):
            cand = os.path.join(SONY_EXPORTS_DIR, os.path.basename(clean_ref))
            if os.path.exists(cand):
                video_file = cand
        elif clean_ref.startswith("/exports/"):
            cand = os.path.join(EXPORTS_DIR, os.path.basename(clean_ref))
            if os.path.exists(cand):
                video_file = cand
        elif os.path.exists(clean_ref):
            video_file = clean_ref

    if not video_file and name:
        for base_d in (SONY_EXPORTS_DIR, EXPORTS_DIR):
            for cand_name in (f"{name}.mp4", f"{name}_preview.mp4"):
                cand = os.path.join(base_d, cand_name)
                if os.path.exists(cand):
                    video_file = cand
                    break
            if video_file:
                break

    if not video_file or not os.path.exists(video_file):
        return web.json_response({"status": "error", "message": "Nu există încă un video randat din care să extrag cover-ul."}, status=404)

    target_dir = os.path.dirname(os.path.abspath(video_file))
    is_sony_dir = os.path.normcase(target_dir) == os.path.normcase(os.path.abspath(SONY_EXPORTS_DIR))
    stem = os.path.splitext(os.path.basename(video_file))[0]
    if stem.endswith("_slice") and name:
        for base_d in (SONY_EXPORTS_DIR, EXPORTS_DIR):
            if os.path.exists(os.path.join(base_d, f"{name}.mp4")):
                video_file = os.path.join(base_d, f"{name}.mp4")
                target_dir = base_d
                is_sony_dir = os.path.normcase(target_dir) == os.path.normcase(os.path.abspath(SONY_EXPORTS_DIR))
                stem = name
                break
    cover_out = os.path.join(target_dir, f"{stem}_cover.jpg")
    t_sec = float(at_sec) if at_sec not in (None, "") else None

    out_path = await asyncio.to_thread(export_instagram_cover, video_file, cover_out, t_sec, cover_title)
    if not out_path or not os.path.exists(out_path):
        return web.json_response({"status": "error", "message": "Nu am putut extrage cadrul de cover."}, status=500)

    url_prefix = "/sony_exports" if is_sony_dir else "/exports"
    return web.json_response({
        "status": "ok",
        "cover_url": f"{url_prefix}/{os.path.basename(out_path)}?t={int(time.time())}",
        "cover_filename": os.path.basename(out_path),
        "exports": list_exports(),
    })


def create_app():
    app = web.Application(client_max_size=500 * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/state", handle_state)
    app.router.add_get("/api/sony_media", handle_sony_media)
    app.router.add_post("/api/ingest_downloads", handle_ingest_downloads)
    app.router.add_post("/api/transcribe", handle_transcribe)
    app.router.add_post("/api/upload", handle_upload)
    app.router.add_post("/api/beat_sync", handle_beat_sync)
    app.router.add_get("/api/media/thumb", handle_media_thumb)
    app.router.add_get("/api/project", handle_get_project)
    app.router.add_get("/api/project/llm_context", handle_llm_context)
    app.router.add_post("/api/project/llm_edit", handle_llm_edit)
    app.router.add_post("/api/project/patch_at", handle_patch_at)
    app.router.add_get("/api/project/watch", handle_project_watch)
    app.router.add_post("/api/project", handle_save_project)
    app.router.add_post("/api/project/new", handle_new_project)
    app.router.add_delete("/api/project", handle_delete_project)
    app.router.add_post("/api/render", handle_render)
    app.router.add_post("/api/inspect_window", handle_inspect_window)
    app.router.add_post("/api/export/cover", handle_generate_cover)
    app.router.add_get("/api/render/status", handle_render_status)
    app.router.add_get("/api/google_photos/status", handle_gphotos_status)
    app.router.add_post("/api/google_photos/client_secrets", handle_gphotos_client_secrets)
    app.router.add_post("/api/google_photos/oauth/start", handle_gphotos_oauth_start)
    app.router.add_get("/api/google_photos/oauth/callback", handle_gphotos_oauth_callback)
    app.router.add_post("/api/google_photos/picker/start", handle_gphotos_picker_start)
    app.router.add_get("/api/google_photos/picker/poll", handle_gphotos_picker_poll)
    app.router.add_post("/api/google_photos/upload_back", handle_gphotos_upload_back)
    app.router.add_post("/api/google_photos/cleanup_temp", handle_gphotos_cleanup_temp)
    app.router.add_static("/sony_exports", SONY_EXPORTS_DIR, show_index=False)
    app.router.add_static("/exports", EXPORTS_DIR, show_index=False)
    app.router.add_static("/thumbs", THUMB_CACHE_DIR, show_index=False)
    return app


if __name__ == "__main__":
    port = int(os.environ.get("STUDIO_PORT", "8765"))
    print(f"Local AI Video Studio UI running at http://localhost:{port} (and on LAN 0.0.0.0:{port})")
    web.run_app(create_app(), host="0.0.0.0", port=port, print=None)
