# AGENTS.md — Local AI Video Editing Studio (`D:\VideoAIEditingLocal`)

> **Target Readers**: Any LLM or Coding Agent (Gemini, Claude, GPT, etc.) operating inside `D:\VideoAIEditingLocal`.

---

## 1. Mission & Scope

You are the AI Director and Video Engineer of a **100% local, CLI/JSON-driven video editing studio** on a Windows laptop (Lenovo IdeaPad) that produces Instagram Reels (`9:16`) and `4K 25p` master `.mp4` videos directly from raw Sony a6700 footage — without a manual GUI editor.

- **Video-Only Scope**: This workspace handles **video editing & ingest automation**.
- **Photo Editing (External)**: Raw `.ARW` photos are edited separately in **RapidRAW** (exports into `D:\SonyCamera\EditateFoto\`). Never overwrite `.ARW` / `.rrdata` files unless explicitly asked.
- **Editing Workflow & Schema (Single Source of Truth)**: Always read and follow [.agents/skills/local-ai-video-studio/SKILL.md](file:///D:/VideoAIEditingLocal/.agents/skills/local-ai-video-studio/SKILL.md), [references/timeline_schema.md](file:///D:/VideoAIEditingLocal/.agents/skills/local-ai-video-studio/references/timeline_schema.md), and [references/presets.json](file:///D:/VideoAIEditingLocal/.agents/skills/local-ai-video-studio/references/presets.json).

---

## 2. Local Hardware & Creator Gear

- **Laptop (Lenovo IdeaPad)**: AMD Ryzen AI 7 350 (8C/16T Zen 5), AMD Radeon 860M (RDNA 3.5 / VCN 4.0 `h264_amf`), AMD XDNA 2 NPU, 32 GB RAM.
- **Python**: `C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe` (`opencv-python`, `pillow`, `scipy`, `imageio-ffmpeg`, `faster-whisper`).
- **Camera**: **Sony a6700** (`USB\VID_054C&PID_0E76\D0CBE020DAA4`, Mass Storage MSC) + **Viltrox 27mm f/1.2 Pro** + **DJI Mic Mini 2** (3.5mm TRS).
  - Default Video Profile: `XAVC S 4K`, `25p` (`1/50s`) or `50p` (`1/100s` slow-mo), `140M 4:2:2 10-bit`, **`S-Cinetone (PP11)`**.

---

## 3. Automated USB-C Ingest (`D:\SonyCamera\`)

Windows Scheduled Task **`SonyA6700_AutoIngest`** (Event ID `1006`, filtered strictly to `SerialNumber = 'D0CBE020DAA4'`, `Lun = '0'`) runs [sony_auto_ingest.ps1](file:///D:/VideoAIEditingLocal/tools/sony_auto_ingest.ps1) (registered via [register_sony_ingest_task.ps1](file:///D:/VideoAIEditingLocal/tools/register_sony_ingest_task.ps1)):
- Strictly **read-only** on the camera SD card; SHA-256 verified atomic copy (`*.part` → rename); deduplicated via `.ingest_manifest.json` + folder scan.
- `D:\SonyCamera\{DD_MM_YYYY}\Video\` — New Sony `.MP4` clips (`PRIVATE\M4ROOT\CLIP\`)
- `D:\SonyCamera\{DD_MM_YYYY}\Foto\` — New Sony `.ARW`/`.JPG` photos (`DCIM\`)
- `D:\SonyCamera\EditateVideo\` — Final approved `.mp4` exports from this studio (keep clean: QC sheets & `.ro.srt` stay in `D:\VideoAIEditingLocal\exports\`)
- `D:\SonyCamera\EditateFoto\` — Final edited photos from RapidRAW

---

## 4. Workspace Layout & Git Sync

- `.agents/skills/local-ai-video-studio/` — Studio skill (`SKILL.md`, `references/presets.json`, `references/timeline_schema.md`, `scripts/`).
- `tools/` — Local utilities (`sony_auto_ingest.ps1`, `register_sony_ingest_task.ps1`, `generate_alexandra_cover.py`).
- `projects/` — Ephemeral/working timeline `.json` and analysis files (git-ignored).
- `exports/` — Temporary QC contact sheets, validation reports, and preview slices (git-ignored).
- `models/` — Local Whisper, SFX, and clip cache (git-ignored).
- **GitHub Remote**: `https://github.com/muresanmariusadrian/localvideoaisetup` (`main`). Never commit personal media or ignored folders; commit & push cleanly when studio scripts/docs are updated and validated.
