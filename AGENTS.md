# AGENTS.md — Local AI Video Editing Studio

100% local, CLI/JSON-driven video editing studio for **Sony a6700** (4K 25p/50p 10-bit 4:2:2 S-Cinetone, Viltrox 27mm f/1.2 Pro, DJI Mic Mini 2) and **iPhone 17** (SDR/HDR) into Instagram `9:16` Reels and `4K` masters.

## Core Rules
- **Concise Output**: Keep progress updates and final replies to 2–4 brief bullets (action, export path, QC status). Never dump raw JSON or long prose.
- **Single Source of Truth**: Follow [.agents/skills/local-ai-video-studio/SKILL.md](.agents/skills/local-ai-video-studio/SKILL.md). Run `.\studio.cmd schema --text` (Windows) or `./studio schema --text` (macOS) for the live CLI/schema cheat sheet; use `reel` for 1-command Reels (`--stop-at storyboard` for review) and `edit batch --ops` for multi-op edits.
- **On-Demand Sharing (`FAMSHARING`)**: Never upload automatically. Only when explicitly asked, stage the `.mp4` in `<Artifact Directory Path>/browser_sandbox/uploads/` and delegate upload to Google Photos (`https://photos.google.com`, **`FAMSHARING`** album) via the `browser` subagent.
- **Git Sync**: Remote `https://github.com/muresanmariusadrian/localvideoaisetup` (`main`). Never commit personal media or git-ignored folders (`projects/`, `exports/`, `models/`, `studio_config.json`).

## Platforms & Media Layout
OS, paths, encoders, fonts, and ONNX/NPU providers are auto-detected in [studio_platform.py](.agents/skills/local-ai-video-studio/scripts/studio_platform.py):
- **Windows (Lenovo Ryzen AI 7 350 / XDNA 2 NPU / Radeon 860M / 32 GB)**: `.\studio.cmd`, `h264_amf` preview, DirectML/VitisAI ONNX offload, media root `D:\SonyCamera\`, USB-C auto-ingest task `SonyA6700_AutoIngest` ([sony_auto_ingest.ps1](tools/sony_auto_ingest.ps1)).
- **macOS (MacBook Air M5 / ANE / 16 GB)**: `./studio`, `h264_videotoolbox` preview, CoreML/MLX offload, media root `~/SonyCamera/` (or `studio_config.json`).
- **Folders**: `<MediaRoot>/{DD_MM_YYYY}/Video/` (raw clips) | `<MediaRoot>/EditateVideo/` (final `.mp4` + `_cover.jpg` only) | `exports/` (QC sheets, `.ro.srt`, slices).
- **Tests**: `python -m unittest discover -s tests -v`.
