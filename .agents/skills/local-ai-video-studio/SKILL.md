---
name: local-ai-video-studio
description: 100% local AI video editing studio for Sony a6700 (4K 25p/50p 4:2:2 10-bit S-Cinetone, Viltrox 27mm f/1.2 Pro, DJI Mic 2) into Instagram 9:16 Reels and 4K masters, with cutting/multi-clip assembly, lossless 4K focal-length crops, curated cinema transitions, Lightroom-style tone/color sliders, on-screen typewriter questions + keyboard SFX, and local Romanian Whisper 1-line subtitles.
---

# Local AI Video Studio (`local-ai-video-studio`)

Token-lean, laptop-first local video editing pipeline for **Sony a6700** & **iPhone 17** footage on **Windows (Lenovo Ryzen AI 7 / 32 GB / `h264_amf`)** and **macOS (MacBook Air M5 / 16 GB / `h264_videotoolbox`)**. OS, paths, fonts, and hardware preview encoders are auto-detected at startup via `studio_platform.py`.

## Fixed Paths & Defaults (No Discovery Needed)
- **Unified CLI Wrapper**: `.\studio.cmd` (Windows) or `./studio` (macOS) — automatically invokes the right Python + `scripts/video_studio_cli.py`.
- **Presets**: `.agents/skills/local-ai-video-studio/references/presets.json` (`alexandra_reel`, `alexandra_cinema_window`, `sony_cinema_reel`, `sony_4k_master`)
- **Camera Inputs**: `D:\SonyCamera\{DD_MM_YYYY}\Video\` (Windows) or `~/SonyCamera/{DD_MM_YYYY}/Video/` (macOS, or `studio_config.json`)
- **Final Export Folder (DEFAULT)**: `<MediaRoot>/EditateVideo/<name>.mp4`
- **Project JSONs**: `projects/<name>.json`
- **QC Scratch Folder**: `exports/` (validation JSONs, contact sheets, `.ro.srt` sidecars, preview slices — keeps `EditateVideo/` clean)
- **Default Quality (`master_max`)**: `libx264`, High Level `5.1`, `CRF 15`, `preset slow`, `maxrate 80M`, `yuv420p` Rec.709, `+faststart`, `AAC 320k` 48kHz `-14 LUFS`. Pass `--quality-profile instagram_max` for smaller IG-tuned exports (`CRF 17`, `medium`, `18M`, `AAC 192k`).

## Token-Lean 3-Step AI Workflow

1. **Analyze Raw Sony / iPhone Clip in One Call (Local CPU/FFmpeg/Whisper)**
   ```bash
   # Windows: .\studio.cmd   |   macOS: ./studio
   ./studio analyze --input "<path_to_clip.mp4|mov>" --output "projects/c0023_analysis.json"
   ```
   - Runs `inspect` + FFmpeg `silencedetect` + Romanian Whisper auto-chunked to **1-line, max 4-word cues** in one command.
   - Prints a tiny summary (metadata, silence gaps, compact cues) to stdout — no bloated word-level token dumps. Use `--no-transcribe` for silent B-roll.

2. **Write Minimal Preset-Based Timeline JSON** → `projects/<name>.json` (see [references/timeline_schema.md](references/timeline_schema.md)):
   - Start with `"preset": "alexandra_reel"` or `"preset": "sony_cinema_reel"` (inherits resolution, 25fps, tone, subtitle style, and question styling).
   - Cut unwanted parts by splitting one source into `clips[]` (`start_sec` + `duration_sec`), alternating lossless 4K `crop_scale` (`1.0` Wide → `1.16` Centered → `1.28` Medium → `1.40` Close-Up) to avoid jump cuts.
   - Add on-screen interviewer questions with a single `"questions": [{"start_sec": ..., "end_sec": ..., "text": "..."}]` entry — Python automatically mutes the off-camera voice, adds real Cherry MX Blue keyboard SFX, and renders the Georgia `typewriter_drop` header.
   - Tune look via `color_adjust` (`temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity`, chroma-only `denoise <= 50`, luma-only `sharpen`, `dehaze`, plus cinema look: `bloom`, `halation`, `vignette`, `film_grain`, 3D `.cube` `lut_path`/`lut_strength`, `shadow_tint`/`highlight_tint`) and optional `voice_enhance: "dji_studio"`.

3. **Render & Visual QC**
   ```bash
   ./studio render --timeline "projects/<name>.json"
   ```
   - Fast iteration: use `--preview` (50% res, OS hardware encoder: `h264_amf` on Windows / `h264_videotoolbox` on macOS), `--around <sec> --window 2.5`, or `patch-at --at <sec>`.
   - One-shot optical stabilization (Cinema L1 Optimal-Path, zero black borders — best on **50fps/60fps** handheld clips; keep 25fps for tripod/static shots): `./studio stabilize --input "<clip.mp4>" --mode cinema --crop-scale 1.10` (or add `"stabilize": "cinema"` in timeline JSON).
   - One-shot optical-flow cinema motion blur (restores 180° natural motion on high-shutter daylight footage like 50fps @ 1/500s): `./studio motion-blur --input "<clip.mp4>" --mode cinema --compare` (or add `"motion_blur": "cinema"` in timeline JSON).
   - Multi-clone / tripod video masking (`clips[].layers[]`): stack 2–3 tripod takes with feathered masks (`"center_third"`, `"right_third"`, `vertical_strip`, `polygon`, `auto_align: true`, `match_exposure: true`) and inspect seams in 1 second via `./studio mask-preview --timeline "projects/<name>.json"`.
   - Confirm `validation.passed == true` and `black_frames_count == 0`, then inspect `exports/<name>_validation_contact_sheet.jpg` with `read_file` before replying.

## Studio Style Rules
- **Concise LLM Output**: Keep progress updates and final replies very short (2–4 brief bullets: action taken, export path, QC result). Never dump raw JSON or verbose logs.
- **Curated Pro Cinema Transitions Only**: Default to **Hard Cuts** (omit `transition_to_next`, ~85% of cuts) between varied 4K focal lengths. Allowed transitions: `dip_to_black` (`0.32–0.65s`), `crossfade` (`0.50–0.80s`), `luma_fade`, `focus_rack` (`0.36–0.55s`), `zoom_in` (`0.40–0.55s`), `whip_pan_right`/`whip_pan_left` (`0.30s` for fast B-roll only). Never use synthetic transition SFX (`enable_transition_sfx: false`).
- **Audio & Subtitles Policy**:
  - Never synthesize procedural music or transition SFX.
  - When speech is present (DJI Mic 2): keep natural voice (`-14 LUFS`) and Romanian `clean_minimal` subtitles.
  - When audio is silent: warn the user, skip subtitles, and export a clean silent video ready for Instagram music.
- **Alexandra Brand Details (`preset: "alexandra_reel"`)**:
  - Spoken subtitles: `segoe` Regular `#FFFFFF` size `46`, 1 line (`subtitle_max_lines: 1`, 3–4 words/cue), `subtitle_y_pct: 49` on `1.16×+` zoom or `55–57` on `1.0×` wide framing.
  - Indoor artificial-light grade: keep `denoise <= 50` (chroma-only, zero luma blur) + subtle luma-only `sharpen: 40–45`, tame highlights (`-24..-30`), lift shadows (`+10..14`).
  - **Consistent Instagram Branding & Cover (MANDATORY for every ready-to-use Instagram Reel)**: Always use the *Sub Lupa Farmacistului* brand look — solid black `#0E0E0E` tilted `+3°` top banner + deep forest green `#144D2E` bottom banner with crisp white Segoe UI — for both intro drop-down title banners (`corner_radius: 0` transparent PNG overlay) and a companion cover photo (`tools/generate_alexandra_cover.py --input <video> --timestamp <sec> --output <MediaRoot>/EditateVideo/<name>_cover.jpg --top-text "<Black Tilted +3°>" --bottom-lines "<Green Line 1>" "<Green Line 2>"`).
- **Google Photos Sharing (`FAMSHARING`)**: Never upload automatically. Only when explicitly requested by the user, stage the target `.mp4` into `<Artifact Directory Path>/browser_sandbox/uploads/` and delegate to the built-in `browser` subagent to upload it to the existing **`FAMSHARING`** shared album on `https://photos.google.com`.
