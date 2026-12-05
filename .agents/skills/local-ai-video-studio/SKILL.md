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
- **Default Instagram Spec**: `resolution: "9:16"` (`1080x1920`), `fps: 25`, `encoder: "libx264"`, `crf: 17`, `preset: "medium"` (Rec.709, `+faststart`, `-14 LUFS` AAC 48kHz — visually lossless smart compression). Use `speed: 0.5` on 50fps clips for true optical 2× slow-motion.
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
   - Keep `color_grade: "none"` for pure S-Cinetone; tune `color_adjust` (`brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity`, optional `denoise`, `dehaze`).
   - Adjust subtitles via `subtitle_style`, `subtitle_y_pct` (`12..88`), `subtitle_font`, `subtitle_color`, `subtitle_size`.
3. **Render Directly to `D:\SonyCamera\EditateVideo\`**
   ```powershell
   & $py $cli render --timeline "D:\VideoAIEditingLocal\projects\<name>.json" --output "D:\SonyCamera\EditateVideo\<name>.mp4" --cover
   ```
   - For fast targeted tweaks without full re-render, use `render --around <sec> --window 2.5 --preview` or `patch-at --at <sec>`.
4. **Mandatory Visual QC**: Confirm `validation.passed == true` and `black_frames_count == 0`, then inspect `<output>_validation_contact_sheet.jpg` with `read_file` before replying.
