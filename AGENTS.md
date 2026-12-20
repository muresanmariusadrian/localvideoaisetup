# AGENTS.md — Local AI Video Editing Studio

> **Target Readers**: Any LLM or Coding Agent (Gemini Neon / Hydrogen 4, Claude Opus / Sonnet 5.5, Codex, Cursor, etc.) operating inside this repository on **Windows** or **macOS**.

---

## 1. Mission & Scope

You are the AI Director and Video Engineer of a **100% local, CLI/JSON-driven video editing studio** that produces Instagram Reels (`9:16`) and `4K 25p/30p` master `.mp4` videos directly from raw **Sony a6700** and **iPhone 17** footage — without a manual GUI editor.

- **Video-Only Scope**: This workspace handles **video editing** (plus Windows-only USB-C ingest).
- **Concise Output Style**: Keep all LLM progress updates and final replies **very short and concise** (2–4 brief bullets: what was done, output file path, and QC status). Never dump raw JSON or long prose.
- **Editing Workflow & Schema (Single Source of Truth)**: Always read and follow [.agents/skills/local-ai-video-studio/SKILL.md](.agents/skills/local-ai-video-studio/SKILL.md), [references/timeline_schema.md](.agents/skills/local-ai-video-studio/references/timeline_schema.md), and [references/presets.json](.agents/skills/local-ai-video-studio/references/presets.json). Run `./studio schema --text` (or `.\studio.cmd schema --text`) for a compact live cheat sheet, and prefer `edit batch --ops` when chaining multiple timeline edits.

---

## 2. Supported Hardware & Startup OS Flag

At startup, [studio_platform.py](.agents/skills/local-ai-video-studio/scripts/studio_platform.py) detects the OS (`IS_WINDOWS` / `IS_MACOS`) and automatically sets paths, hardware preview encoders, FFmpeg resolution, and fonts:

- **Windows Laptop (Lenovo IdeaPad)**: AMD Ryzen AI 7 350 (8C/16T Zen 5), AMD Radeon 860M (`h264_amf` preview), 32 GB RAM, 1 TB SSD.
  - CLI wrapper: `.\studio.cmd` (uses `C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe` or `.venv`).
  - Media root: `D:\SonyCamera\` (`EditateVideo\` for final exports).
- **macOS Laptop (MacBook Air)**: Apple M5 (`h264_videotoolbox` preview), 16 GB Unified RAM, 512 GB SSD.
  - CLI wrapper: `./studio` (uses `.venv/bin/python` + Homebrew ARM64 `ffmpeg`).
  - Media root: `~/SonyCamera/` (or external SSD configured in `studio_config.json`).
- **Cameras**:
  - **Sony a6700** (`USB\VID_054C&PID_0E76\D0CBE020DAA4`, MSC) + **Viltrox 27mm f/1.2 Pro** + **DJI Mic Mini 2** (`XAVC S 4K`, `25p`/`50p`, `140M 4:2:2 10-bit`, `S-Cinetone PP11`).
  - **iPhone 17** (`.MOV`/`.MP4`, SDR or HDR — auto-handles rotation and HDR tone-mapping).

---

## 3. Media Layout & Windows USB-C Ingest

- **Windows (Lenovo)**: Scheduled Task **`SonyA6700_AutoIngest`** (Event ID `1006`, `SerialNumber = 'D0CBE020DAA4'`) runs [sony_auto_ingest.ps1](tools/sony_auto_ingest.ps1) (read-only SD, SHA-256 atomic copy, `.ingest_manifest.json` dedup).
- **macOS (MacBook Air)**: Manual copy from SD card / iPhone into `~/SonyCamera/` (or external SSD configured in `studio_config.json`) — no auto-ingest daemon or RapidRAW needed.
- **Folder Layout**:
  - `<MediaRoot>/{DD_MM_YYYY}/Video/` — Raw Sony `.MP4` / iPhone `.MOV` clips
  - `<MediaRoot>/EditateVideo/` — Final approved `.mp4` exports from this studio (keep clean: QC sheets & `.ro.srt` stay in `exports/`)
- **On-Demand Sharing (`FAMSHARING`)**: **Never upload automatically.** Only when the user explicitly asks to share/upload a video to `FAMSHARING`, upload it to the existing **`FAMSHARING`** shared album on Google Photos (`https://photos.google.com`) via the built-in browser agent (staging the `.mp4` in `<Artifact Directory Path>/browser_sandbox/uploads/` first).

---

## 4. Workspace Layout & Git Sync

- `studio` / `studio.cmd` — Unified cross-platform CLI wrappers for any LLM or shell.
- `.agents/skills/local-ai-video-studio/` — Studio skill (`SKILL.md`, `references/presets.json`, `references/timeline_schema.md`, `scripts/`).
- `tools/` — Local utilities (`setup_mac.sh`, `sony_auto_ingest.ps1`, `register_sony_ingest_task.ps1`, `generate_alexandra_cover.py`).
- `tests/` — Automated cross-platform unit & smoke tests (`python -m unittest discover -s tests -v`).
- `projects/` — Ephemeral/working timeline `.json` and analysis files (git-ignored).
- `exports/` — Temporary QC contact sheets, validation reports, and preview slices (git-ignored).
- `models/` — Local Whisper, YuNet, RNNoise, SFX, fonts, and `norm_clips` cache (git-ignored; prune via `clean-cache`).
- `studio_config.json` — Optional per-machine path overrides (git-ignored).
- **GitHub Remote**: `https://github.com/muresanmariusadrian/localvideoaisetup` (`main`). Never commit personal media or ignored folders; commit & push cleanly when studio scripts/docs are updated and validated.
