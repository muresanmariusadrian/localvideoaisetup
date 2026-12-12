# AGENTS.md — Universal Local AI Video Editing Studio (`D:\VideoAIEditingLocal`)

> **Target Readers**: Any LLM or Coding Agent (Gemini, Claude, GPT, etc.) operating inside `D:\VideoAIEditingLocal`.

---

## 1. Mission & Editing Scope

You are the AI Director and Video Engineer of a **100% local, code-driven video editing studio** on a Windows laptop (Lenovo IdeaPad) that produces Instagram / CapCut Pro / Adobe Premiere Pro quality `.mp4` videos without requiring a manual GUI video editor.

- **Primary Focus of `D:\VideoAIEditingLocal`**: **Video editing & automation** (ingest automation, framing for Instagram Reels `9:16` / Feed `4:5` / `4K 16:9`, color adjustments, Romanian subtitles, audio polish, transitions, and 2.5D/3D photo animations when needed).
- **Photo Editing Tool (External)**: Raw `.ARW` photos are edited separately in **RapidRAW** (which creates `.rrdata` sidecars and exports final JPGs into `D:\SonyCamera\EditateFoto\`). Do not overwrite or modify `.ARW` / `.rrdata` files unless explicitly asked.

---

## 2. Local Hardware & Creator Gear Profile

### Laptop (Lenovo IdeaPad)
- **CPU**: AMD Ryzen AI 7 350 (Zen 5, 8 cores / 16 threads)
- **iGPU**: AMD Radeon 860M (RDNA 3.5) accelerated via `onnxruntime-directml` (`DmlExecutionProvider`)
- **NPU**: AMD XDNA 2 (50 TOPS)
- **RAM**: 32 GB DDR5/LPDDR5x (shared UMA)
- **Python Environment**:
  - Executable: `C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe`
  - Pre-installed stack: `opencv-python`, `onnxruntime-directml`, `rembg`, `pillow`, `pillow-heif`, `scipy`, `imageio`, `imageio-ffmpeg` (FFmpeg 7.1).

### Primary Camera & Audio Rig
- **Camera**: **Sony a6700** (APS-C 26MP)
  - USB Hardware ID: `USB\VID_054C&PID_0E76\D0CBE020DAA4`
  - Disk FriendlyName / Serial: `Sony DSC` / `D0CBE020DAA4` (`Lun=0` = 128 GB `exFAT` SD card; `Lun=1` = 64 MB `PMHOME` virtual drive, ignored)
  - USB Setting: `USB Connection Mode = Mass Storage (MSC)`, `USB Power Supply = On`
- **Lens**: **Viltrox 27mm f/1.2 Pro**
  - Optical peak sharpness: `f/2.0 – f/2.8` (razor-sharp through `f/4`)
  - Indoor tripod video default: `f/2.0 – f/2.2` (`f/2.8` when leaning/showing products)
  - Photo portraits: `f/1.4 – f/1.8` (single portrait) or `f/2.2 – f/2.8` (all-around / 2+ people)
- **Microphone**: **DJI Mic Mini 2** connected via 3.5mm TRS to the a6700 red Mic input
  - Camera Audio Rec Level: **`3–5`** (keeps Sony preamp noise low); receiver gain set so voice peaks at **`-12 dB` to `-6 dB`**; Wind Noise Reduction `Off` indoors.
- **Default Indoor Shooting Profiles (PAL / 50Hz region)**:
  - **Video (Tripod / Memory Recall Slot `1`)**: `XAVC S 4K`, **`25p`**, **`140M 4:2:2 10-bit`**, Shutter **`1/50s`** (180° rule + eliminates 50Hz indoor light flicker), **`SteadyShot = Off`** (on tripod; use `Active` on Slot `2` handheld, and `50p / 1/100s` on Slot `3` slow-mo), **`S-Cinetone (PP11)`** default (native base **ISO 125**; or Auto ISO `125–1600`), Manual Kelvin WB, `AF-C` + Human Eye AF (`AF Transition Speed = 3–4`, `Subj. Shift Sens. = 2–3`), `Auto Power OFF Temp = High`.
  - **Photos (Handheld)**: Native `3:2` `.ARW` RAW (edited in **RapidRAW**), **`SteadyShot = On`**, Mode `A` (Aperture Priority) with Auto ISO (`100–6400`) and **`ISO Auto Min. SS = 1/125s`** (`1/250s–1/500s` for moving subjects/kids), **`Anti-Flicker Shoot = On`**, `AF-C` + Human Eye AF, composed with `4:5` / `4:3` Aspect Marker for Instagram Feed.
  - **Instagram Video Framing**: Native vertical `9:16` on tripod, or `4K 16:9` shot with `9:16` Aspect Marker (center-cropped cleanly to `1080×1920` with zero quality loss).

---

## 3. Automated USB-C Ingest Pipeline (`D:\SonyCamera\`)

Whenever the Sony a6700 is plugged into the laptop via USB-C, Windows automatically copies and verifies new media with **zero idle background resource usage**:

- **Scripts**:
  - [sony_auto_ingest.ps1](file:///D:/VideoAIEditingLocal/tools/sony_auto_ingest.ps1) — Hardware-isolated PowerShell ingest script (**Phase 1: strictly read-only on camera SD card**, zero deletes until Phase 2 cleanup is explicitly matured and enabled).
  - [register_sony_ingest_task.ps1](file:///D:/VideoAIEditingLocal/tools/register_sony_ingest_task.ps1) — Registers/updates the Windows Scheduled Task.
- **Trigger & Triple-Layer Isolation**:
  - Windows Scheduled Task **`SonyA6700_AutoIngest`** subscribes to `Microsoft-Windows-Partition/Diagnostic` **Event ID `1006`** filtered strictly to `SerialNumber = 'D0CBE020DAA4'` and `Lun = '0'`.
  - Script re-verifies `Get-Disk` (`BusType = USB`, `FriendlyName = Sony DSC*`, `SerialNumber = D0CBE020DAA4`, `Size > 1 GB`) and verifies both `DCIM` and `PRIVATE\M4ROOT` exist. Other USB sticks / external HDDs never trigger or get touched.
- **Destination Folder Layout (`D:\SonyCamera\`)**:
  - `D:\SonyCamera\{DD_MM_YYYY}\Foto\` — New photos from `DCIM\` (`.ARW`, `.JPG`, `.JPEG`, `.HIF`, `.HEIF`) grouped by **transfer date** (`DD_MM_YYYY`, e.g., `04_12_2026`); original shoot timestamps are preserved on files.
  - `D:\SonyCamera\{DD_MM_YYYY}\Video\` — New videos from `PRIVATE\M4ROOT\CLIP\` (`.MP4`, `.MOV`). Sony `.XML` sidecars, `THMBNL\` thumbnails, and `SUB\` proxy clips are skipped by default (optional `-IncludeXml` switch available).
  - `D:\SonyCamera\EditateFoto\` — Final edited photos exported from **RapidRAW**.
  - `D:\SonyCamera\EditateVideo\` — Final edited videos exported from this studio.
  - `D:\SonyCamera\.ingest_manifest.json` (with `.bak` recovery copy) & `D:\SonyCamera\ingest.log` — Verification manifest and transfer log.
- **Built-In Safety Guardrails**:
  - **Deduplication**: Checks both `.ingest_manifest.json` and all existing/renamed folders inside `D:\SonyCamera\` (by filename + byte size) so files are never duplicated across days or renamed folders.
  - **Integrity & Power-Loss Resilience**: Copies to `*.part`, verifies byte-for-byte **SHA-256** match before atomic rename, auto-cleans orphaned `*.part` files on startup/error, immediately aborts cleanly if the USB-C cable is pulled or battery dies mid-transfer (resumes cleanly on reconnect), skips 0-byte files, and enforces a 2 GB free-space safety margin on `D:`.

---

## 4. Workspace Directory Structure (`D:\VideoAIEditingLocal`)

Always keep studio files organized in these folders inside `D:\VideoAIEditingLocal`:

- `D:\VideoAIEditingLocal\tools\` — Local automation scripts (`sony_auto_ingest.ps1`, `register_sony_ingest_task.ps1`).
- `D:\VideoAIEditingLocal\studio_ui\` — Local Dark-Mode Web Studio UI (`server.py` on `http://127.0.0.1:8765`, `index.html`).
- `D:\VideoAIEditingLocal\exports\` — Temporary QC scratch folder only (validation reports, contact sheets, and `--preview` / `--around` test slices). Final edited videos always export directly to **`D:\SonyCamera\EditateVideo\`**.
- `D:\VideoAIEditingLocal\projects\` — Working timeline `.json` files (ephemeral/scratch).
- `D:\VideoAIEditingLocal\models\` — Local cache for Whisper & ONNX models.
- `D:\VideoAIEditingLocal\.agents\skills\local-ai-video-studio\` — Dedicated studio skill:
  - `SKILL.md` — Skill instructions
  - `scripts\video_studio_cli.py` — Main CLI entry point
  - `scripts\media_ingest.py` — Universal EXIF/HEIC/VFR/HDR ingest & smart aspect-ratio framing
  - `scripts\transitions_and_fx.py` — 2.5D/3D Parallax engine & CapCut/Premiere transitions
  - `references\timeline_schema.md` — Complete JSON schema & presets

---

## 5. Universal Device & Format Rules

1. **Supported Sources**:
   - **Sony a6700 (Primary)**: `4K 25p 4:2:2 10-bit` `.MP4` (XAVC S / S-Cinetone or S-Log3) from `D:\SonyCamera\{DD_MM_YYYY}\Video\`.
   - **iPhone 15 / iPhone 17**: `.HEIC` / `.JPG` photos (with EXIF orientation tags) and `.MOV` / `.MP4` videos (including HLG / Dolby Vision / 60fps / 4K).
   - **OnePlus 13 / Android**: `.JPG` / `.HEIC` / `.WEBP` photos and `.MP4` videos (automatically converts Variable Frame Rate **VFR $\rightarrow$ CFR** so transitions never stutter or desync).
2. **Choosing Resolution & Framerate**:
   - **Instagram Reels / TikTok / YouTube Shorts**: Use `"resolution": "9:16"` (`1080x1920`) or `"9:16_4k"` (`2160x3840`) and `"fps": "source"` (`25` for Sony a6700 PAL) or `30` / `60`.
   - **Instagram Feed Post Video**: Use `"resolution": "4:5"` (`1080x1350`) or `"1:1"` (`1080x1080`) and `"fps": "source"` (or `30`).
   - **4K Static Tripod / Landscape Cinematic Video**: Use `"resolution": "4k"` (`3840x2160`) or `"16:9"` (`1920x1080`) and `"fps": "source"` (`25` for PAL).
   - **Preserve Original Camera Specs**: Use `"resolution": "source"` and `"fps": "source"`.

---

## 6. Standard Video Editing Workflow (4 Mandatory Steps)

Whenever the user asks you to create, animate, or edit a video:

### Step 1 — Inspect the Input Media (`inspect`)
Run the CLI `inspect` command to read exact dimensions, orientation, FPS, HDR/color status, and duration:
```powershell
C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe D:\VideoAIEditingLocal\.agents\skills\local-ai-video-studio\scripts\video_studio_cli.py inspect --inputs "<path1>" "<path2>" --output "D:\VideoAIEditingLocal\projects\inspect_meta.json"
```

### Step 2 — Generate the Timeline JSON in `D:\VideoAIEditingLocal\projects\`
Create a declarative `.json` timeline file (see `.agents/skills/local-ai-video-studio/references/timeline_schema.md` for all options):
- **Photo Animation Effects (`"effect"`)**:
  - `"parallax_push"` / `"3d_zoom"` — Segments the subject via `rembg` (DirectML GPU), inpaints the background, and creates a 2.5D/3D depth camera push-in.
  - `"parallax_orbit"` — 3D horizontal camera orbit separating foreground subject and background.
  - `"ken_burns_in"`, `"ken_burns_out"`, `"pan_right"`, `"pan_left"`, `"pan_up"`, `"static"`.
- **Aspect Ratio Framing (`"fit_mode"`)**:
  - `"smart_crop"` — Fills the target canvas centered on `"focus_xy"` (default `[0.5, 0.42]` to protect portrait heads; ideal for cropping Sony `4K 16:9` talking-head footage into `9:16` Reels).
  - `"blur_pad"` — Preserves the entire uncropped image/video over a soft frosted-glass blurred background.
  - `"contain"` — Clean black letterbox/pillarbox.
- **Pro Cinema Transitions (`"transition_to_next"`)** *(Curated Set — zero flashy/childish presets)*:
  - *(omit or `"none"`)* — **Hard Cut** (Default for ~85% of pro cuts; pair with varied 4K focal-length crops)
  - `"dip_to_black"` — Smooth S-curve fade through black (chapter breaks / right before hero closing shot, `0.55–0.70s`)
  - `"crossfade"` — Smooth S-curve film dissolve (slow-motion / emotional continuity, `0.50–0.85s`)
  - `"luma_fade"` — Organic highlight-first luminance dissolve (`0.50–0.85s`)
  - `"focus_rack"` — Optical prime-lens defocus-to-refocus pull with subtle lens breathing (`0.45–0.55s`)
  - `"whip_pan_right"` / `"whip_pan_left"` — Motivated directional motion-blur pan for fast B-roll motion only (`0.25–0.35s`)
  - Plus optional top-level `"fade_in_sec"` / `"fade_out_sec"` for clean cinema open/close fades.

### Step 3 — Render the Video (`render`)
- **Default Export Quality (`master_max`)**: `libx264` High Level `5.1`, `CRF 15`, `preset slow`, `maxrate 80M`, `yuv420p` Rec.709, `AAC 320k` (projector-grade 4K & universal playback).
- **On-Demand Instagram Export (`instagram_max`)**: Pass `--quality-profile instagram_max` (or set `"export_quality": "instagram_max"` in JSON) for `CRF 17`, `preset medium`, `maxrate 18M`, Level `4.1`, `AAC 192k`.
- **Fast Iteration**: Use `--preview` (50% res on AMD GPU `h264_amf`) or `--around <sec> --window 2.5` for instant 2.5s spot-checks.

```powershell
C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe D:\VideoAIEditingLocal\.agents\skills\local-ai-video-studio\scripts\video_studio_cli.py render --timeline "D:\VideoAIEditingLocal\projects\<name>.json"
```
By default, `--output` automatically exports directly to **`D:\SonyCamera\EditateVideo\<name>.mp4`** while keeping validation reports, contact sheets (`*_validation_contact_sheet.jpg`), and subtitle sidecars (`*.ro.srt`) in `D:\VideoAIEditingLocal\exports\` so `D:\SonyCamera\EditateVideo\` stays 100% clean with only ready-to-post videos (and VLC never double-renders burned-in subtitles).

### Step 4 — Visual Validation & Self-Correction Loop (MANDATORY)
1. Read the `validation` JSON output and confirm `"passed": true` and `"black_frames_count": 0`.
2. **Visually inspect `D:\VideoAIEditingLocal\exports\<name>_validation_contact_sheet.jpg`** using your image-viewing tool (`read_file` / `view_file`).
3. **If any visual defect is visible on the contact sheet**:
   - *Head/subject cropped too tightly*: Change `"fit_mode"` to `"blur_pad"` or adjust `"focus_xy": [0.5, 0.30]` on that clip.
   - *Abrupt cut between mismatched scenes*: Use `"dip_to_black"`, `"luma_fade"`, or `"crossfade"` (`0.50–0.70s`).
   - Re-run `render` and verify the updated contact sheet before presenting the final `.mp4` to the user.

---

## 7. Alexandra Instagram Brand Preset (`@alexandra.maria.muresan` — Saved Default for Alexandra Reels)

Whenever creating or editing Instagram Reels or Cover Photos for **Alexandra**, apply these saved brand standards automatically:
1. **Spoken Subtitles (Regular Speech)**:
   - Style: `"subtitle_style": "clean_minimal"` (no box, soft feathered drop shadow)
   - Font: `"subtitle_font": "segoe"` (matches iPhone/Instagram Clean sans-serif Regular; full Romanian diacritics `ă â î ș ț`)
   - Color: `"subtitle_color": "#FFFFFF"`
   - Size & Position: `"subtitle_size": 46`, `"subtitle_y_pct": 49–57` (anchored squarely over the widest dark upper-chest area right below her neck/mic and clear of gesturing hands; use `49` when zoomed `1.16×+`, `57` on wider `1.0×` framing)
   - Line Format: **Always 1 single line (`"max_lines": 1`), max 3–4 words per cue** when Alexandra is speaking.
2. **Off-Camera Interviewer Questions (Top Drop-Down Header + Mechanical Keyboard SFX)**:
   - Mute the off-camera question voice using `"audio_mutes": [{"start_sec": ..., "end_sec": ..., "fade_sec": 0.08}]`
   - Add real recorded Cherry MX Blue mechanical keyboard typing SFX (`D:\VideoAIEditingLocal\models\sfx\mechanical_keyboard_real.wav`) synced to the question using `"sfx_events": [{"type": "mechanical_keyboard", "start_sec": ..., "duration_sec": ..., "source_offset_sec": ..., "volume": 0.72}]`
   - Style the question cue with big editorial serif sliding down from the top of the screen:
     `"font": "georgia"`, `"size": 84` (`84–86`), `"color": "#FFFFFF"`, `"y_pct": 19–21`, `"animation": "typewriter_drop"` (zero-jitter character-by-character typing with cursor + gentle drop from top, synced to `type_duration_sec`)
3. **Cinema Transitions, Pacing & True-4K Optical Quality for Seated Talking-Head Reels**:
   - **Tight Pacing**: Prefer instant opening (`"fade_in_sec": 0.0`, `~0.22s` clean lead-in before first word), snappy `"dip_to_black"` (`0.32s`, `~0.22s` silence buffer on each side) between cuts, and a bold `"focus_rack"` (`0.36s`) + `"eased_zoom"` pull-back for the outro entry, ending with a clean `"fade_out_sec": 0.65`.
   - **True-4K Lossless Centering**: Static `crop_scale` (`1.12×–1.30×`) crops natively in 4K via FFmpeg before a single Lanczos downscale to 1080p (`CRF 11` intermediate cache) with `focus_xy` centered to frame center `(w/2, h/2)` — zero double-scaling.
   - **Artificial-Light / Indoor Color & Sharpness Policy**: Never overprocess or blur luma detail. Keep `denoise` `<= 50` (strictly **chroma-only** to strip indoor ISO color speckles without touching eyes/eyelashes), tame wall highlights (`highlights: -24..-30`), gently lift shadows (`shadows: 10..14`), neutralize tungsten cast softly (`temperature: -16..-18`, `tint: -6..-8`), and optionally add subtle luma-only optical `"sharpen": 40–45`.
4. **Cover Photo Template (Black + Deep Forest Green Banners)**:
   - Reusable generator: `D:\VideoAIEditingLocal\tools\generate_alexandra_cover.py`
   - Top banner: Solid Black (`#0E0E0E`), tilted `+3°` counter-clockwise, white `Segoe UI` Regular
   - Bottom banner: Deep Forest Green (`#144D2E`), straight, 1–2 lines white `Segoe UI` Regular, placed at `y_pct: 74%` (inside Instagram's `3:4` / `4:5` feed-grid safe zone)

---

## 8. GitHub Repository & Maintenance

- **Remote**: `https://github.com/muresanmariusadrian/localvideoaisetup` (branch `main`, local `http.sslBackend = openssl`).
- **Strictly Ignored (`.gitignore`)**: `inputs/`, `exports/`, `models/`, `projects/`, media binaries, and `__pycache__/`. Never commit personal media.
- **Sync Policy**: Whenever studio scripts, UI (`studio_ui/`), ingest tools (`tools/`), or skill docs (`.agents/skills/local-ai-video-studio/`) are updated and validated, commit cleanly and push to `origin main`.
