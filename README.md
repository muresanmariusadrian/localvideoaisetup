# Local AI Video Studio

A **100% local, CLI/JSON-driven AI video editing studio** that turns raw **Sony a6700** (`4K 25p/50p 4:2:2 10-bit S-Cinetone`) and **iPhone 17** (`.MOV` / `.MP4`, SDR/HDR) videos into **Instagram 9:16 Reels** and **4K masters**—without a manual GUI editor.

---

## What It Does
- **Multi-clip cutting & assembly** from compact JSON timelines (`projects/<name>.json`).
- **Lossless 4K focal-length crops** (`1.0×` → `1.40×` Lanczos) & auto face-focus reframing to avoid jump cuts.
- **Curated cinema transitions** (`dip_to_black`, `crossfade`, `luma_fade`, `focus_rack`, `zoom_in`, `whip_pan`).
- **Lightroom-style tone/color sliders** (`temperature`, `tint`, `highlights`, `shadows`, `clarity`, chroma-only `denoise`, luma-only `sharpen`, HDR tone-mapping for iPhone clips).
- **On-screen typewriter questions** (`questions[]`) with automatic voice mute + real Cherry MX Blue keyboard SFX.
- **Local Romanian speech-to-text** (`faster-whisper` `large-v3-turbo`) auto-chunked into 1-line, 3–4 word subtitles (`ă â î ș ț`) + `-14 LUFS` audio normalization.
- **Branded Reels cover generator** (`tools/generate_alexandra_cover.py`).

---

## Supported Machines (Startup OS Flag)

On startup, [studio_platform.py](.agents/skills/local-ai-video-studio/scripts/studio_platform.py) detects `IS_WINDOWS` / `IS_MACOS` and configures paths, fonts, FFmpeg, and preview encoding automatically:

| Machine | OS | Hardware | Preview Encoder | Default Media Root |
|---|---|---|---|---|
| **Lenovo IdeaPad** | Windows | Ryzen AI 7 350, Radeon 860M, 32 GB RAM, 1 TB SSD | `h264_amf` | `D:\SonyCamera` |
| **MacBook Air** | macOS | Apple M5, 16 GB Unified RAM, 512 GB SSD | `h264_videotoolbox` | `~/SonyCamera` *(or external SSD via `studio_config.json`)* |

Final exports always use **`libx264`** (`master_max`: CRF 15 `slow`, AAC 320k; `instagram_max`: CRF 17 `medium`, AAC 192k).

---

## Dependencies & Setup

Core dependencies ([requirements.txt](requirements.txt)): **Python 3.11–3.14**, **FFmpeg**, `numpy`, `opencv-python`, `pillow`, `scipy`, `imageio-ffmpeg`, `faster-whisper`.

### Windows (Lenovo IdeaPad)
Already configured with Python 3.14 and `D:\SonyCamera\`:
```powershell
.\studio.cmd doctor
```

### macOS (MacBook Air M5 — Checkout & Setup)
1. **Install Homebrew** (if not installed):
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. **Clone & run one-shot setup** (installs ARM64 `ffmpeg`, Python 3.12+, `.venv`, Python packages, creates `studio_config.json`, runs `./studio doctor` and unit tests):
   ```bash
   git clone https://github.com/muresanmariusadrian/localvideoaisetup.git ~/VideoAIEditingLocal
   cd ~/VideoAIEditingLocal
   ./tools/setup_mac.sh
   ```
3. **Copy optional brand assets from Windows** (git-ignored):
   - `models/sfx/mechanical_keyboard_real.wav` → `~/VideoAIEditingLocal/models/sfx/`
   - `segoeui.ttf` & `segoeuib.ttf` → `~/Library/Fonts/` *(for exact Alexandra Reel typography; macOS falls back to SF Pro/Arial otherwise)*
4. **512 GB SSD tip**: Put raw Sony/iPhone footage in `~/SonyCamera/` or point `"media_root"` in `studio_config.json` to an external USB-C SSD (e.g. `/Volumes/SonySSD/SonyCamera`).

---

## How an LLM Should Use This Repo

Works with **any multimodal tool-calling LLM** (Gemini Neon / Hydrogen 4, Claude Opus 5.5 / Sonnet 5.5, Cursor, Codex). All agents read [AGENTS.md](AGENTS.md) (via [CLAUDE.md](CLAUDE.md) / [GEMINI.md](GEMINI.md)) and [SKILL.md](.agents/skills/local-ai-video-studio/SKILL.md).

**3-Step Workflow** (`./studio` on macOS | `.\studio.cmd` on Windows):
1. **Analyze** raw Sony/iPhone clip (metadata + silence gaps + Romanian Whisper cues):
   ```bash
   ./studio analyze --input "<clip.mp4|mov>" --output projects/<name>_analysis.json
   ```
2. **Write preset JSON** (`projects/<name>.json`) using [timeline_schema.md](.agents/skills/local-ai-video-studio/references/timeline_schema.md) (`preset: "alexandra_reel"`, `"sony_cinema_reel"`, or `"sony_4k_master"`).
3. **Render & QC**:
   ```bash
   ./studio render --timeline projects/<name>.json
   ```
   Confirm `validation.passed == true`, inspect `exports/<name>_validation_contact_sheet.jpg`, and reply concisely with the output path and key edits. Use `--preview` or `--around <sec>` for fast iterations.
