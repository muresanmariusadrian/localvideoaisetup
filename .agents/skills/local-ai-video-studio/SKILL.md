---
name: local-ai-video-studio
description: 100% local AI video editing studio for Sony a6700 (4K 25p/50p 4:2:2 10-bit S-Cinetone, Viltrox 27mm f/1.2 Pro, DJI Mic 2) into Instagram 9:16 Reels and 4K masters, with cutting/multi-clip assembly, lossless 4K focal-length crops, curated cinema transitions, Lightroom-style tone/color sliders, on-screen typewriter questions + keyboard SFX, and local Romanian Whisper 1-line subtitles.
---

# Local AI Video Studio

CLI wrapper: `.\studio.cmd` (Windows) or `./studio` (macOS). Run `./studio schema --text` (~250 tokens) for all commands, presets, transitions, and layouts. Full field reference: [references/timeline_schema.md](references/timeline_schema.md).

## Defaults
- **Preset**: `alexandra_golden_slate` (default optical cinema look — zero AI matting, zero flicker). Other presets in `references/presets.json`: `alexandra_reel`, `alexandra_cinema_window`, `sony_cinema_reel`, `sony_4k_master`.
- **Paths**: Inputs `<MediaRoot>/{DD_MM_YYYY}/Video/`, timelines `projects/<name>.json`, finals `<MediaRoot>/EditateVideo/<name>.mp4`, QC scratch `exports/`.
- **Quality**: `master_max` (default archive: x264 CRF 15, `slow`, 80M, AAC 320k). Pass `--quality-profile instagram_max` for IG-hardened upload (x264 CRF 17, `slow`, 15M, `aq-mode=3`, High@L4.1, bt709, AAC 192k, two-pass `-14 LUFS`).

## 1-Command Shortcut & 3-Step Workflow

- **1-Command Reel** (runs `analyze → draft → check → storyboard → render` in one call; use `--stop-at storyboard` for approval):
  ```bash
  ./studio reel --input "<clip.mp4>" --preset alexandra_golden_slate --drop-retakes --drop-bloopers --stop-at storyboard
  ```
- **Pure-FFmpeg 10-bit Fast Path**: Auto-engaged on clean cuts without Python-only FX (`rembg`, DIS blur, subtitles, pictures) — preserves 10-bit S-Cinetone and skips `norm_clips` (override via `--no-fast-path`).

1. **Analyze & Auto-Draft** (when doing custom multi-clip edits):
   ```bash
   ./studio analyze --input "<clip_or_folder>" --visual --output "projects/<name>_analysis.json"
   ./studio draft --analysis "projects/<name>_analysis.json" --preset alexandra_golden_slate --output "projects/<name>.json"
   ```
   Use `--no-transcribe` for silent B-roll or folder indexing; `--drop-retakes --drop-bloopers` in `draft`.

2. **Refine via Atomic Edits** (prefer `edit batch --ops -` over rewriting JSON):
   - Transcript-native & timeline edits: `./studio edit <batch|cut-phrase|zoom-phrase|broll-phrase|hook-phrase|cut-range|add-question|add-broll|add-picture|add-bw-fade|color|audio|reframe|clip>`.
   - Key levers: lossless 4K `crop_scale` (`1.0 → 1.16 → 1.28 → 1.40`), `questions[]` (auto-mutes voice + Cherry MX Blue SFX + Georgia `typewriter_drop`), `b_roll[]`, `pictures[]`, `j_cut_sec`/`l_cut_sec`, `voice_enhance` (`ai_studio`/`dji_studio`/`voice_isolation`), `auto_reframe`, `stabilize`, `motion_blur`, `clips[].layers[]`.
   - Pro NLE handoff: `./studio export-otio --timeline "projects/<name>.json"` writes a DaVinci Resolve–ready `.otio`.

3. **Check, Storyboard & Render**:
   ```bash
   ./studio check --timeline "projects/<name>.json"
   ./studio storyboard --timeline "projects/<name>.json"
   ./studio render --timeline "projects/<name>.json" --quality-profile instagram_max
   ```
   Fast iteration: `--preview` (50% res, HW encoder) or `--around <sec> --window 2.5`. Confirm `validation.passed == true`, `audio_clipped == false`, and inspect `exports/<name>_validation_contact_sheet.jpg` via `read_file` before replying.

## Cinema & Brand Rules
- **Transitions**: Default to **Hard Cuts** (~85%) between varied 4K focal lengths. Allowed: `dip_to_black`, `crossfade`, `luma_fade`, `focus_rack`, `zoom_in`, `bw_fade`, `whip_pan_right`/`whip_pan_left` (fast B-roll only). Always `enable_transition_sfx: false`; never synthesize music.
- **Audio/Subs**: Keep natural DJI Mic 2 voice (`-14 LUFS` linear two-pass) + Romanian `clean_minimal` 1-line subs (3–4 words). If audio is silent, warn user and skip subs.
- **Alexandra Brand Standard (`alexandra_golden_slate`)**:
  - Compare `storyboard` against `models/golden_reference_alexandra.jpg` (when present) and nudge only `brightness`, `temperature`, `tint`, or `highlights` per shoot.
  - Subtitles: `segoe` Regular `#FFFFFF` size `46`, 1 line, `subtitle_y_pct: 49` (`1.16×+` zoom) or `55–59` (`1.0×` wide).
  - **Cover (MANDATORY for IG Reels)**: *Sub Lupa Farmacistului* style — solid `#0E0E0E` tilted `+3°` top banner + `#144D2E` green bottom banner with white Segoe UI. Pass directly on `render` or `reel`:
    `--cover --cover-top-text "<Top>" --cover-bottom-lines "<Line 1>" "<Line 2>"` (uses [generate_alexandra_cover.py](../../../tools/generate_alexandra_cover.py)).
- **Sharing (`FAMSHARING`)**: Manual only when explicitly asked — stage `.mp4` in `<Artifact Directory Path>/browser_sandbox/uploads/` and use the `browser` subagent for Google Photos `FAMSHARING`.
