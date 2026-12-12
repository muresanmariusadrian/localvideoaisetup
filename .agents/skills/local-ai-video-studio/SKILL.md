---
name: local-ai-video-studio
description: 100% local AI video editing studio for Sony a6700 (4K 25p/50p 4:2:2 10-bit S-Cinetone, DJI Mic 2) and phone clips into Instagram 9:16 Reels, with cutting/multi-clip assembly, true 50→25fps slow-motion, Lightroom-style color/tone sliders (brightness, contrast, saturation, highlights, shadows, clarity, denoise, dehaze), and local Romanian Whisper subtitles (clean_minimal + custom Y-position, font, color, size).
---

# Local AI Video Studio (`local-ai-video-studio`)

Token-lean, AI-first local video editing pipeline on **AMD Ryzen AI 7 350 + Radeon 860M (DirectML) + XDNA 2 NPU + 32 GB RAM**.

## Default Paths & Specs (No Discovery Needed)
- **Python**: `C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe`
- **CLI**: `D:\VideoAIEditingLocal\.agents\skills\local-ai-video-studio\scripts\video_studio_cli.py`
- **Web UI (Dark Mode, English)**: `D:\VideoAIEditingLocal\studio_ui\server.py` (`http://127.0.0.1:8765`)
- **Camera Inputs**: `D:\SonyCamera\{DD_MM_YYYY}\Video\` (auto-ingested Sony a6700 `4K 25p/50p 4:2:2 10-bit S-Cinetone`)
- **Final Export Folder (DEFAULT)**: `D:\SonyCamera\EditateVideo\<name>.mp4`
- **Project JSONs**: `D:\VideoAIEditingLocal\projects\<name>.json`
- **Default Export Quality (`master_max`)**: `export_quality: "master_max"` (`libx264`, Level `5.1`, `crf: 15`, `preset: "slow"`, `maxrate: 80M`, `yuv420p` Rec.709, `+faststart`, `AAC 320k` 48kHz `-14 LUFS`) — projector-grade 4K/master quality that is also 100% compatible with Instagram/phones.
- **On-Demand Instagram Export (`instagram_max`)**: Pass `--quality-profile instagram_max` (or set `export_quality: "instagram_max"`) when specifically requested for smaller IG-tuned files (`libx264`, Level `4.1`, `crf: 17`, `preset: "medium"`, `maxrate: 18M`, `AAC 192k`).
- **Default Framing & FPS**: `resolution: "9:16"` (`1080x1920`) for Reels or `"4k"` / `"source"` (`3840x2160`) for projector/landscape masters, `fps: 25` (`source` for PAL). Use `speed: 0.5` on 50fps clips for true optical 2× slow-motion.
- **Default Subtitles**: `subtitle_style: "clean_minimal"` (no background box, soft drop shadow, `bahnschrift` font, `#FAF9F6`, `subtitle_y_pct: 74`, `subtitle_size: 46`). Full Romanian diacritics (`ă, â, î, ș, ț`).

## Fast 4-Step AI Workflow

1. **Inspect & Transcribe (if speech)**
   ```powershell
   $py = "C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe"
   $cli = "D:\VideoAIEditingLocal\.agents\skills\local-ai-video-studio\scripts\video_studio_cli.py"
   & $py $cli inspect --inputs "D:\SonyCamera\...\C0004.MP4" --output "D:\VideoAIEditingLocal\projects\meta.json"
   & $py $cli transcribe --input "D:\SonyCamera\...\C0004.MP4" --language ro --style clean_minimal --output "D:\VideoAIEditingLocal\projects\subs.json"
   ```
2. **Write Minimal Timeline JSON** → `D:\VideoAIEditingLocal\projects\<name>.json` (see [references/timeline_schema.md](references/timeline_schema.md)):
   - Cut unwanted parts by splitting one source into multiple `clips[]` entries with `start_sec` + `duration_sec`.
   - Keep `color_grade: "none"` for pure S-Cinetone; tune `color_adjust` (`temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity`, chroma-only `denoise` `<= 50`, optional luma-only `sharpen`, `dehaze`).
   - Adjust subtitles via `subtitle_style`, `subtitle_y_pct` (`12..88`), `subtitle_font`, `subtitle_color`, `subtitle_size`.
3. **Render Directly to `D:\SonyCamera\EditateVideo\` (Automatic Default)**
   ```powershell
   & $py $cli render --timeline "D:\VideoAIEditingLocal\projects\<name>.json"
   ```
   - `--output` defaults automatically to `D:\SonyCamera\EditateVideo\<name>.mp4`, while QC contact sheets & validation JSONs are saved cleanly in `D:\VideoAIEditingLocal\exports\`.
   - For fast targeted tweaks without full re-render, use `render --around <sec> --window 2.5 --preview` or `patch-at --at <sec>`.
4. **Mandatory Visual QC**: Confirm `validation.passed == true` and `black_frames_count == 0`, then inspect `<output>_validation_contact_sheet.jpg` with `read_file` before replying.

## Preferred Studio Cinema Style (User-Approved Default)
When editing Sony a6700 `4K 25p 4:2:2 10-bit S-Cinetone` footage into cinematic Reels:
- **Multi-Focal-Length Cuts from 4K (Lossless)**: Avoid same-scale jump cuts on tripod footage. Alternate shot sizes using lossless 4K→1080p crops (`crop` + `scale=1080:1920:flags=lanczos,setsar=1`): **Wide (`1.0×`) → Medium (`1.30–1.35×`) → Wide (`1.04×`) → Close-Up (`1.40×`) → Intimate Hero Portrait**. Cut out all dead air, walk-aways, and unfocused transitions.
- **Pro Cinema Transitions Only (Curated 5-Option Set)**: All gimmicky CapCut-style transitions (`light_leak`, `glitch_rgb`, `spin`, `shake_impact`, `zoom_blur`, `split_slide`, `flash_white`, `film_roll`) are removed, and synthetic transition SFX default to `false`. Use **Hard Cuts** (`none` / omitted, default for ~85% of cuts) between varied focal lengths, plus only: `dip_to_black` (chapter breaks / hero closing shot), `crossfade` (slow-mo/emotional), `luma_fade` (organic highlight dissolve), `focus_rack` (optical lens blur pull), or motivated `whip_pan_right`/`whip_pan_left` (fast B-roll motion only). Add optional `fade_in_sec` (`0.8–1.0s`) and `fade_out_sec` (`1.2–1.4s`) at the timeline level.
- **S-Cinetone Studio Cinema Grade (10-bit FFmpeg)**:
  `eq=contrast=1.06:brightness=0.015:saturation=1.05:gamma=1.02,curves=r=0/0.015 0.5/0.51 1/0.99:g=0/0.012 0.5/0.50 1/0.99:b=0/0.018 0.5/0.49 1/0.97,unsharp=3:3:0.35:3:3:0.0,vignette=angle=PI/5:eval=init`
  Encode with `libx264`, `CRF 15`, `preset slow`, `bt709`, `+faststart` (`master_max` default).
- **Audio & Subtitles Policy**:
  - **Never synthesize AI/procedural music or transition SFX.**
  - **When camera speech is present (DJI Mic)**: Keep clean natural voice (`-14 LUFS`) and generate **Romanian subtitles only** (`clean_minimal`).
  - **When camera audio is silent/missing**: Warn the user, skip subtitles completely (no English placeholder captions), and export a clean silent video ready for real music (e.g., Ludovico Einaudi in Instagram Reels).
- **Clean `EditateVideo\` Folder**: Write temporary QC contact sheets/reports to `D:\VideoAIEditingLocal\exports\` or scratch — keep `D:\SonyCamera\EditateVideo\` clean with only the final approved `.mp4` exports (and final branded cover `.jpg` when requested).

## Alexandra Instagram Brand Preset (Saved Default for Alexandra Reels)
- **Spoken Subtitles**: `subtitle_style: "clean_minimal"`, `subtitle_font: "segoe"`, `subtitle_size: 46`, `subtitle_color: "#FFFFFF"`, `subtitle_y_pct: 49–57` (wide dark upper-chest area right below neck/mic; `49` on `1.16×+` zoomed framing, `57` on `1.0×`), **always 1 single line (`max_lines: 1`, max 3–4 words per cue)** (matches iPhone/IG Clean Regular).
- **Off-Camera Questions**: Mute interviewer voice via `audio_mutes`, add real Cherry MX Blue keyboard recording (`models/sfx/mechanical_keyboard_real.wav`) via `sfx_events` (`type: "mechanical_keyboard"`, `volume: 0.72`), and render question cue with `font: "georgia"`, `size: 84`, `color: "#FFFFFF"`, `y_pct: 20`, `animation: "typewriter_drop"` (zero-jitter character-by-character typing with cursor + gentle drop from top).
- **Seated Talking-Head Pacing, True-4K Centering & Artificial-Light Grade**: Prefer instant non-black start (`fade_in_sec: 0.0`), snappy `dip_to_black` (`0.32s`) between native 4K-cropped focal-length steps (`1.16×–1.30×`, `focus_xy` centered), bold `focus_rack` (`0.36s`) + `eased_zoom` pull-back into the outro, and `fade_out_sec: 0.65`. Keep `denoise <= 50` (chroma-only, zero luma blur) + subtle luma-only `sharpen: 40–45`, taming highlights (`-24..-30`) and lifting shadows (`+10..14`) without overprocessing.
- **Branded Cover Photo**: Run `tools/generate_alexandra_cover.py --input <video> --timestamp <sec> --output <jpg> --top-text "<Black Tilted +3°>" --bottom-lines "<Green Line 1>" "<Green Line 2>"` (Black `#0E0E0E` + Deep Forest Green `#144D2E` at `y=74%` IG grid safe zone).
