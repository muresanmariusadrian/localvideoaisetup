---
name: local-ai-video-studio
description: 100% local AI video editing studio for Sony a6700 (4K 25p/50p 4:2:2 10-bit S-Cinetone, Viltrox 27mm f/1.2 Pro, DJI Mic 2) into Instagram 9:16 Reels and 4K masters, with cutting/multi-clip assembly, lossless 4K focal-length crops, curated cinema transitions, Lightroom-style tone/color sliders, on-screen typewriter questions + keyboard SFX, and local Romanian Whisper 1-line subtitles.
---

# Local AI Video Studio (`local-ai-video-studio`)

Token-lean, laptop-first local video editing pipeline for **Sony a6700** & **iPhone 17** footage on **Windows (Lenovo Ryzen AI 7 / 32 GB / `h264_amf`)** and **macOS (MacBook Air M5 / 16 GB / `h264_videotoolbox`)**. OS, paths, fonts, and hardware preview encoders are auto-detected at startup via `studio_platform.py`.

## Fixed Paths & Defaults (No Discovery Needed)
- **Unified CLI Wrapper**: `.\studio.cmd` (Windows) or `./studio` (macOS) — automatically invokes the right Python + `scripts/video_studio_cli.py`. Run `./studio schema --text` for a ~250-token cheat sheet of all commands, presets, transitions, and layouts.
- **Presets**: `.agents/skills/local-ai-video-studio/references/presets.json` (`alexandra_golden_slate` *[default natural optical cinema look — zero AI matting, zero flicker]*, `alexandra_reel`, `alexandra_cinema_window`, `sony_cinema_reel`, `sony_4k_master`)
- **Camera Inputs**: `D:\SonyCamera\{DD_MM_YYYY}\Video\` (Windows) or `~/SonyCamera/{DD_MM_YYYY}/Video/` (macOS, or `studio_config.json`)
- **Final Export Folder (DEFAULT)**: `<MediaRoot>/EditateVideo/<name>.mp4`
- **Project JSONs**: `projects/<name>.json`
- **QC Scratch Folder**: `exports/` (validation JSONs, contact sheets, `.ro.srt` sidecars, preview slices — keeps `EditateVideo/` clean)
- **Default Quality (`master_max`)**: `libx264`, High Level `5.1`, `CRF 15`, `preset slow`, `maxrate 80M`, `yuv420p` Rec.709, `+faststart`, `AAC 320k` 48kHz `-14 LUFS`. Pass `--quality-profile instagram_max` for smaller IG-tuned exports (`CRF 17`, `medium`, `18M`, `AAC 192k`).

## Token-Lean 3-Step AI Workflow

1. **Analyze & Auto-Draft Locally in One/Two Calls (Local CPU/FFmpeg/Whisper)**
   ```bash
   # Windows: .\studio.cmd   |   macOS: ./studio
   ./studio analyze --input "<path_to_clip_or_folder>" --visual --output "projects/c0023_analysis.json"
   ./studio draft --analysis "projects/c0023_analysis.json" --preset alexandra_golden_slate --output "projects/c0023_draft.json"
   ```
   - `analyze` runs `inspect` + FFmpeg `silencedetect` + Romanian Whisper auto-chunked to **1-line, max 4-word cues** in one command (use `--no-transcribe` for silent B-roll). Add `--visual` for a low-RAM keyframe contact sheet + `recommended_focus_xy` + `best_cover_timestamps` + exposure/motion hints; pass a **folder** path (`--no-transcribe --visual`) to index an entire shoot into one visual sheet + compact clip table with `tone`/`brightness`/`motion` tags.
   - `draft` runs 100% locally in <2ms to auto-cut dead air/pauses, alternate lossless 4K `crop_scale` (`1.0 → 1.16 → 1.28`), flag/drop retakes (`--drop-retakes`) and blooper chatter (`--drop-bloopers`), and ripple-remap all subtitle timestamps into a ready-to-render `projects/<name>.json`.

2. **Write Minimal Preset-Based Timeline JSON** → `projects/<name>.json` (see [references/timeline_schema.md](references/timeline_schema.md)):
   - Start with `"preset": "alexandra_golden_slate"` or `"preset": "sony_cinema_reel"` (inherits resolution, 25fps, tone, subtitle style, and question styling).
   - Cut unwanted parts by splitting one source into `clips[]` (`start_sec` + `duration_sec`), alternating lossless 4K `crop_scale` (`1.0` Wide → `1.16` Centered → `1.28` Medium → `1.40` Close-Up) to avoid jump cuts.
   - Add on-screen interviewer questions with a single `"questions": [{"start_sec": ..., "end_sec": ..., "text": "..."}]` entry — Python automatically mutes the off-camera voice, adds real Cherry MX Blue keyboard SFX, and renders the Georgia `typewriter_drop` header.
   - Tune look via `color_adjust` (`temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity`, chroma-only `denoise <= 50`, luma-only `sharpen`, `dehaze`, plus cinema look: `bloom`, `halation`, `vignette`, `film_grain`, 3D `.cube` `lut_path`/`lut_strength`, `shadow_tint`/`highlight_tint`), B&W color fades (`bw_fade_in_sec`/`bw_fade_out_sec`, `color_fades[]`, per-clip `bw_fade`, or `bw_fade` transition), and neural/studio voice polish (`voice_enhance`: `"ai_studio"` RNNoise neural denoising + studio EQ, `"voice_isolation"` for noisy rooms/streets, `"dji_studio"`, or `"subtle"` — processed strictly on the voice stem so music/SFX stay untouched).
   - Add moving video B-roll cutaways over continuous A-roll speech via `b_roll[]` (`layout`: `fullscreen`, `pip_top_right`, `pip_top_left`, `pip_bottom_right`, `pip_bottom_left`, `split_top`, `top_card`; `volume: 0.0` default) and smooth J-cuts/L-cuts via per-clip `j_cut_sec` / `l_cut_sec`.
   - Enable dynamic 16:9→9:16 subject/face tracking via `"auto_reframe": "track_face"` (or `"gentle"` / `"dynamic"` — YuNet neural face detection + L1 optimal-path virtual gimbal smoothing) or run one-shot `./studio reframe --input "<clip.mp4>" --mode track_face --compare`.
   - Share pictures inside videos cleanly via top-level `pictures[]` (`layout`: `top_card`, `center_showcase`, `pip_top_right`, `polaroid`, `split_top`, `fullscreen`; `animation`: `pop_in`, `fade`, `slide_down`, `slide_up`, `slide_left`, `slide_right`, `zoom_in`; EXIF auto-orientation, `max_height_pct`, `caption`, `dim_background`, `ken_burns`) or as full-frame photo cutaway clips directly in `clips[]`.

3. **Pre-Flight Check, Instant Storyboard & Render**
   ```bash
   ./studio check --timeline "projects/<name>.json"
   ./studio storyboard --timeline "projects/<name>.json"
   ./studio render --timeline "projects/<name>.json"
   ```
   - `check` lints the JSON in <50ms (catches typos, missing files, trim bounds, and prints a 1-line-per-clip text storyboard).
   - `storyboard` renders 8 WYSIWYG proxy keyframes (with color grade, `auto_reframe`, `zoom_moments`, B&W fades, `b_roll[]`, `pictures[]`, and subtitles, guaranteeing coverage of overlay windows) into `exports/<name>_storyboard.jpg` in ~1–2s without encoding an MP4.
   - Fast iteration & transcript-native editing: use `./studio edit <batch|add-picture|add-broll|add-bw-fade|add-question|cut-range|cut-phrase|zoom-phrase|broll-phrase|hook-phrase|reframe|clip|color|audio>` for atomic timeline updates by timestamp **or by quoting spoken Romanian/English phrases directly** (`batch --ops <json|file|->` chains multiple ops in one process), `--preview` (50% res, OS hardware encoder), `--around <sec> --window 2.5`, or `patch-at --at <sec>`.
   - One-shot optical stabilization (Cinema L1 Optimal-Path, zero black borders — best on **50fps/60fps** handheld clips; keep 25fps for tripod/static shots): `./studio stabilize --input "<clip.mp4>" --mode cinema --crop-scale 1.10` (or add `"stabilize": "cinema"` in timeline JSON).
   - One-shot optical-flow cinema motion blur (restores 180° natural motion on high-shutter daylight footage like 50fps @ 1/500s): `./studio motion-blur --input "<clip.mp4>" --mode cinema --compare` (or add `"motion_blur": "cinema"` in timeline JSON).
   - Multi-clone / tripod video masking (`clips[].layers[]`): stack 2–3 tripod takes with feathered masks (`"center_third"`, `"right_third"`, `vertical_strip`, `polygon`, `auto_align: true`, `match_exposure: true`) and inspect seams in 1 second via `./studio mask-preview --timeline "projects/<name>.json"`.
   - Confirm `validation.passed == true`, `audio_clipped == false` (verify `integrated_lufs` / `true_peak_dbtp` when audio is present), and no unexpected `black_frames_count` (`0` on hard cuts; a few frames are expected during `dip_to_black` or fade-in/out), then inspect `exports/<name>_validation_contact_sheet.jpg` with `read_file` before replying.

## Studio Style Rules
- **Concise LLM Output**: Keep progress updates and final replies very short (2–4 brief bullets: action taken, export path, QC result). Never dump raw JSON or verbose logs.
- **Curated Pro Cinema Transitions Only**: Default to **Hard Cuts** (omit `transition_to_next`, ~85% of cuts) between varied 4K focal lengths. Allowed transitions: `dip_to_black` (`0.32–0.65s`), `crossfade` (`0.50–0.80s`), `luma_fade`, `focus_rack` (`0.36–0.55s`), `zoom_in` (`0.40–0.55s`), `bw_fade` (`0.60–0.80s`), `whip_pan_right`/`whip_pan_left` (`0.30s` for fast B-roll only). Never use synthetic transition SFX (`enable_transition_sfx: false`).
- **Audio & Subtitles Policy**:
  - Never synthesize procedural music or transition SFX.
  - When speech is present (DJI Mic 2): keep natural voice (`-14 LUFS`) and Romanian `clean_minimal` subtitles.
  - When audio is silent: warn the user, skip subtitles, and export a clean silent video ready for Instagram music.
- **Alexandra Brand Details (MANDATORY Golden Color Standard — `preset: "alexandra_golden_slate"`)**:
  - **Consistent Brand Color Scheme**: Always default to `"preset": "alexandra_golden_slate"` (*V1 — Golden Amber Cinema*: warm `#FFD5A5` highlights, `cool_teal` shadows, velvety blacks, natural non-yellow skin, `sharpen: 30`). Before every render, visually compare the `storyboard` against `models/golden_reference_alexandra.jpg` (when present) and nudge **only** `brightness`, `temperature`, `tint`, or `highlights` per shoot to match the golden reference's exposure and skin tone while keeping the brand signature intact.
  - Spoken subtitles: `segoe` Regular `#FFFFFF` size `46`, 1 line (`subtitle_max_lines: 1`, 3–4 words/cue), `subtitle_y_pct: 49` on `1.16×+` zoom or `55–57` on `1.0×` wide framing (`68` on medium-close framing).
  - **Consistent Instagram Branding & Cover (MANDATORY for every ready-to-use Instagram Reel)**: Always use the *Sub Lupa Farmacistului* brand look — solid black `#0E0E0E` tilted `+3°` top banner + deep forest green `#144D2E` bottom banner with crisp white Segoe UI — for both intro drop-down title banners (`corner_radius: 0` transparent PNG overlay) and a companion cover photo (`tools/generate_alexandra_cover.py --input <video> --timestamp <sec> --output <MediaRoot>/EditateVideo/<name>_cover.jpg --top-text "<Black Tilted +3°>" --bottom-lines "<Green Line 1>" "<Green Line 2>"`).
- **Google Photos Sharing (`FAMSHARING`)**: Never upload automatically. Only when explicitly requested by the user, stage the target `.mp4` into `<Artifact Directory Path>/browser_sandbox/uploads/` and delegate to the built-in `browser` subagent to upload it to the existing **`FAMSHARING`** shared album on `https://photos.google.com`.
