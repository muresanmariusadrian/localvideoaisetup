# Local AI Video Studio

A **100% local, CLI/JSON-driven AI video editing studio** that turns raw **Sony a6700** (`4K 25p/50p 4:2:2 10-bit S-Cinetone`) and **iPhone 17** (`.MOV` / `.MP4`, SDR/HDR) footage into **Instagram 9:16 Reels** and **4K masters**—with zero cloud uploads and no manual GUI timeline editing.

---

## Why We Have It

Traditional GUI editors require repetitive manual cutting, subtitling, reframing, and color tweaking on every clip. This studio offloads the entire edit to a fast local Python + OpenCV + FFmpeg + ONNX/NPU pipeline controlled by compact JSON timelines and atomic CLI commands—so either a human or any multimodal AI agent (Gemini, Claude, Codex, Cursor) can direct a full Reel in seconds.

---

## Key Capabilities

- **1-Command Reel Pipeline**: `reel` runs `analyze --visual → draft → check → storyboard → render (instagram_max) + brand cover` in one call (add `--stop-at storyboard` for quick visual approval).
- **Pure-FFmpeg 10-Bit Single-Pass Fast Path**: Clean cuts without Python-only FX (`rembg`, DIS blur, subtitles, pictures) auto-compile into one FFmpeg `filter_complex`—preserving Sony 10-bit S-Cinetone, skipping `norm_clips` disk churn, and cutting render time & RAM dramatically (`ffmpeg_fast_path.py`).
- **NPU / GPU Offload**: Auto-selects `VitisAI (XDNA 2 NPU) → DirectML (Radeon 860M) → CoreML (Apple M5 ANE) → CPU` for ONNX matting/vision (`studio_platform.py`), plus optional **AMD Lemonade Server** (`VIDEO_STUDIO_LEMONADE_URL`) and **macOS `mlx-whisper`** for off-CPU transcription.
- **Natural Cinematic IG Delivery**: IG-hardened `instagram_max` (`libx264` CRF 17, `slow`, `15M`, `aq-mode=3`, `deblock=-1,-1`, `bt709`), two-pass linear `-14 LUFS` `loudnorm` (zero voice pumping), subtle `-54 dB` room-tone continuity during muted questions, auto HDR tone-mapping on iPhone clips & B-roll, and inline QC validation.
- **Transcript-Native & Batch Editing**: Quote spoken phrases (`cut-phrase`, `zoom-phrase`, `broll-phrase`, `hook-phrase`) or chain atomic edits in one process via `edit batch --ops <json|file|->`.
- **Pro Motion, Overlays & NLE Handoff**: YuNet `reframe`, Cinema L1 `stabilize`, DIS 180° `motion-blur`, `b_roll[]`, `pictures[]`, `j_cut_sec`/`l_cut_sec`, multi-clone `clips[].layers[]`, unified brand `--cover` (`--cover-top-text` / `--cover-bottom-lines`), and zero-dependency `export-otio` for DaVinci Resolve / Premiere Pro.

---

## Project Structure

```text
├── studio / studio.cmd                      # Cross-platform CLI wrappers (macOS / Windows)
├── AGENTS.md, CLAUDE.md, GEMINI.md          # Single source of truth for AI agents
├── requirements.txt                         # Python dependencies
├── .agents/skills/local-ai-video-studio/
│   ├── SKILL.md                             # Compact operational guide for agents
│   ├── references/                          # presets.json (with `extends`) & timeline_schema.md
│   └── scripts/                             # CLI + engine modules (ffmpeg_fast_path, ai_workflow, audio, color/FX, reframe, stabilize, motion_blur, broll, masking)
├── tools/                                   # setup_mac.sh, generate_alexandra_cover.py, Windows USB-C Sony auto-ingest
├── tests/                                   # Automated cross-platform unit & E2E tests (100 tests)
├── projects/                                # Working timeline & analysis JSONs (git-ignored)
├── exports/                                 # Temporary QC contact sheets, reports, .otio & slices (git-ignored)
└── models/                                  # Local Whisper, YuNet, RNNoise, SFX & norm_clips cache (git-ignored; prune via `clean-cache`)
```

---

## Supported Platforms (Auto-Detected via `studio_platform.py`)

| OS / Machine | Hardware | Preview / Offload | Default Media Root |
|---|---|---|---|
| **Windows** (Lenovo IdeaPad) | Ryzen AI 7 350 (XDNA 2 NPU), Radeon 860M, 32 GB | `h264_amf`, DirectML / VitisAI / Lemonade | `D:\SonyCamera` |
| **macOS** (MacBook Air) | Apple M5 (ANE), 16 GB Unified RAM | `h264_videotoolbox`, CoreML / `mlx-whisper` | `~/SonyCamera` *(or `studio_config.json`)* |

- **Quality Profiles**: `master_max` (archive: `libx264` CRF 15, `slow`, `80M`, L5.1, AAC 320k) | `instagram_max` (IG upload: `libx264` CRF 17, `slow`, `15M`, `aq-mode=3`, L4.1, `bt709`, AAC 192k).
- **Setup**: Windows `.\studio.cmd doctor` (optional USB-C ingest via `tools/register_sony_ingest_task.ps1`) | macOS `./tools/setup_mac.sh` | Tests `python -m unittest discover -s tests -v`.

---

## How to Use It

Use `.\studio.cmd` on Windows or `./studio` on macOS. Run `./studio schema --text` for a ~300-token live cheat sheet.

- **Fastest (1-Command Reel)**:
  ```bash
  ./studio reel -i "<clip.mp4>" -p alexandra_golden_slate --drop-retakes --drop-bloopers --stop-at storyboard
  ./studio reel -i "<clip.mp4>" -p alexandra_golden_slate --drop-retakes --drop-bloopers --cover --cover-top-text "Top Banner" --cover-bottom-lines "Line 1" "Line 2"
  ```
- **Custom Multi-Step Edit**:
  ```bash
  ./studio analyze -i "<clip_or_folder>" --visual -o projects/reel_analysis.json
  ./studio draft -a projects/reel_analysis.json -p alexandra_golden_slate --drop-retakes --drop-bloopers -o projects/reel.json
  ./studio edit batch -t projects/reel.json --ops ops.json
  ./studio check -t projects/reel.json --strict
  ./studio storyboard -t projects/reel.json
  ./studio render -t projects/reel.json --quality-profile instagram_max --cover
  ```
- **DaVinci Resolve / Premiere Handoff**: `./studio export-otio -t projects/reel.json`

Final exports land in `<MediaRoot>/EditateVideo/<name>.mp4`. Confirm `validation.passed == true`, `audio_clipped == false`, and inspect `exports/<name>_validation_contact_sheet.jpg`.
