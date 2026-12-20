# Local AI Video Studio

A **100% local, CLI/JSON-driven AI video editing studio** that turns raw **Sony a6700** (`4K 25p/50p 4:2:2 10-bit S-Cinetone`) and **iPhone 17** (`.MOV` / `.MP4`, SDR/HDR) footage into **Instagram 9:16 Reels** and **4K masters**—with zero cloud uploads and no manual GUI timeline editing.

---

## Why We Have It

Traditional GUI editors require repetitive manual cutting, subtitling, reframing, and color tweaking on every clip. This studio offloads the entire edit to a fast local Python + OpenCV + FFmpeg pipeline controlled by compact JSON timelines and atomic CLI commands—so either a human or any multimodal AI agent (Gemini, Claude, Codex, Cursor) can direct a full Reel in seconds.

---

## Features

- **One-Shot Analysis & Visual B-Roll Picker**: `analyze` inspects media, detects silence, transcribes Romanian/English speech (`faster-whisper` `large-v3-turbo`), and indexes entire shoot folders into one contact sheet with `tone` (`warm/neutral/cool`), `brightness` (`dark/balanced/bright`), and `motion` (`static/moving`) tags.
- **Instant Auto-Draft Rough Cuts**: `draft` cuts dead air, alternates lossless 4K focal crops (`1.0× → 1.28×`) to prevent jump cuts, flags/drops retakes (`--drop-retakes`) and Romanian/English blooper chatter (`--drop-bloopers`), and ripple-remaps all subtitles in `<2 ms`.
- **Transcript-Native & Single-Process Batch Editing**: Edit by quoting spoken words (`cut-phrase`, `zoom-phrase`, `broll-phrase`, `hook-phrase`) or chain multiple edits atomically in one process via `edit batch --ops <json|file|->`.
- **Dynamic Reframing, Stabilization & Motion Blur**: YuNet face-tracking `reframe` / `auto_reframe` (16:9 → 9:16), Cinema L1 optimal-path `stabilize`, and optical-flow 180° cinema `motion-blur` (available both inside timelines and as standalone one-shot commands).
- **B-Roll, Picture Overlays, J/L-Cuts & Masking**: Moving video `b_roll[]` over uninterrupted dialogue, smooth `j_cut_sec`/`l_cut_sec` audio overlaps, animated `pictures[]` cards, and feathered multi-clone tripod masking (`clips[].layers[]` + `mask-preview`).
- **Cinema Color Grade & Curated Transitions**: Lightroom-style tone/color sliders, 3D `.cube` LUTs, bloom/halation/grain, timed B&W fades, HDR tone-mapping, and pro transitions (`dip_to_black`, `crossfade`, `luma_fade`, `focus_rack`, `zoom_in`, `bw_fade`, `whip_pan_right`, `whip_pan_left`).
- **Studio Voice, Typewriter Questions, Subtitles & Covers**: RNNoise neural voice polish (`ai_studio`, `voice_isolation`, `dji_studio`, `subtle`), on-screen typewriter `questions[]` with auto voice mute + Cherry MX Blue keyboard SFX, 1-line Romanian subtitles (`ă â î ș ț`), and branded Reels covers (`tools/generate_alexandra_cover.py`).
- **Fast Pre-Flight & Automated Audio/Video QC**: `<50 ms` `check` linter, ~2 s WYSIWYG `storyboard` proxy sheets, hardware-accelerated `--preview` / `--around` renders, and post-render validation checking black frames, exposure jumps, integrated loudness (`LUFS`), and true-peak clipping (`dBTP`).

---

## Project Structure

```text
├── studio / studio.cmd                      # Cross-platform CLI wrappers (macOS / Windows)
├── AGENTS.md, CLAUDE.md, GEMINI.md          # Single source of truth for AI agents
├── requirements.txt                         # Python dependencies
├── .agents/skills/local-ai-video-studio/
│   ├── SKILL.md                             # Compact operational guide for agents
│   ├── references/                          # presets.json & timeline_schema.md
│   └── scripts/                             # CLI + engine modules (ai_workflow, audio, color/FX, reframe, stabilize, motion_blur, broll, masking)
├── tools/                                   # setup_mac.sh, generate_alexandra_cover.py, Windows USB-C Sony auto-ingest scripts
├── tests/                                   # Automated cross-platform unit & smoke tests
├── projects/                                # Working timeline & analysis JSONs (git-ignored)
├── exports/                                 # Temporary QC contact sheets, reports & preview slices (git-ignored)
└── models/                                  # Local Whisper, YuNet, RNNoise, SFX & norm_clips cache (git-ignored; prune via `clean-cache`)
```

---

## Requirements & Dependencies

### Supported Platforms (Auto-Detected via `studio_platform.py`)

| OS / Machine | Hardware | Preview Encoder | Default Media Root |
|---|---|---|---|
| **Windows** (Lenovo IdeaPad) | Ryzen AI 7 350, Radeon 860M, 32 GB RAM | `h264_amf` | `D:\SonyCamera` |
| **macOS** (MacBook Air) | Apple M5, 16 GB Unified RAM | `h264_videotoolbox` | `~/SonyCamera` *(or external SSD via `studio_config.json`)* |

Final masters always encode with **`libx264`** (`master_max`: CRF 15 `slow`, AAC 320k; `instagram_max`: CRF 17 `medium`, AAC 192k).

### Software Dependencies
- **Python 3.11–3.14** and **FFmpeg** (with `libx264` & `ebur128`).
- Python packages ([requirements.txt](requirements.txt)): `numpy`, `opencv-python`, `pillow`, `scipy`, `imageio-ffmpeg`, `faster-whisper`, `onnxruntime`, `rembg`.

### Quick Setup & Verification
- **Windows**: Run `.\studio.cmd doctor` (verifies Python, FFmpeg, `h264_amf`, and models). Optional USB-C Sony a6700 auto-ingest is registered via `tools/register_sony_ingest_task.ps1`.
- **macOS**: Clone and run `./tools/setup_mac.sh` (installs Homebrew ARM64 `ffmpeg`, `.venv`, packages, creates `studio_config.json`, and runs `./studio doctor` + tests). Optional brand assets (`models/sfx/mechanical_keyboard_real.wav`, `segoeui.ttf`) can be copied into `models/sfx/` and `~/Library/Fonts/`.
- **Tests**: Run `python -m unittest discover -s tests -v` anytime to verify the full suite.

---

## How to Use It

Use `.\studio.cmd` on Windows or `./studio` on macOS. Run `./studio schema --text` anytime for a compact cheat sheet of all commands, presets, and options.

1. **Analyze** a raw clip (or a whole shoot folder with `--no-transcribe --visual` for B-roll picking):
   ```bash
   ./studio analyze -i "<clip_or_folder>" --visual -o projects/reel_analysis.json
   ```
2. **Auto-Draft** a clean rough cut (auto-cuts silences, retakes, and blooper chatter):
   ```bash
   ./studio draft -a projects/reel_analysis.json -p alexandra_reel --drop-retakes --drop-bloopers -o projects/reel.json
   ```
3. **Refine & Pre-Flight** with single-process batch edits (`--ops` accepts a JSON file, inline JSON string, or `-` for stdin), linter, and 2-second storyboard:
   ```bash
   ./studio edit batch -t projects/reel.json --ops ops.json
   ./studio check -t projects/reel.json --strict
   ./studio storyboard -t projects/reel.json
   ```
4. **Render & Verify QC** (add `--preview` or `--around <sec>` for fast iterations):
   ```bash
   ./studio render -t projects/reel.json
   ```
   Final exports land in `<MediaRoot>/EditateVideo/<name>.mp4`. Confirm `validation.passed == true`, `audio_clipped == false`, and inspect `exports/<name>_validation_contact_sheet.jpg`.

### Using with AI Agents
Point any tool-calling LLM at this repo—agents automatically load [AGENTS.md](AGENTS.md) and [SKILL.md](.agents/skills/local-ai-video-studio/SKILL.md) (with [timeline_schema.md](.agents/skills/local-ai-video-studio/references/timeline_schema.md)) to run the workflow end to end.
