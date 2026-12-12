# Timeline JSON Schema — Compact Reference

Consumed by `video_studio_cli.py render --timeline <file.json> --output "D:\SonyCamera\EditateVideo\<name>.mp4"`.

## Top-Level Fields
| Field | Type | Default | Notes |
|---|---|---|---|
| `resolution` | string | `"9:16"` | `"9:16"` (1080×1920), `"9:16_4k"`, `"4:5"`, `"1:1"`, `"16:9"`, `"4k"`, `"source"` |
| `fps` | int/str | `25` | `25` (cinematic PAL), `50`, `60`, `"source"` |
| `export_quality` | string | `"master_max"` | `"master_max"` (default: x264 CRF 15, `slow`, max 80M, Level 5.1, AAC 320k — projector & universal) or `"instagram_max"` (on demand: x264 CRF 17, `medium`, max 18M, Level 4.1, AAC 192k) |
| `encoder` | string | `"libx264"` | `"libx264"` (default) or `"h264_amf"` (fast AMD GPU preview) |
| `crf` / `preset` | int/str | `15` / `"slow"` | Inherited from `export_quality` (`15`/`"slow"` for `master_max`; `17`/`"medium"` for `instagram_max`) |
| `color_grade` | string | `"none"` | Keep `"none"` for pure S-Cinetone (or preset name) |
| `color_adjust` | object | `{}` | `temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity` (`-100..100`); `denoise` (`1..50` chroma-only, `>50` adds light luma), `sharpen` (`0..100` luma-only optical micro-sharpen), `dehaze` (`0..100`) |
| `subtitle_style` | string | `"clean_minimal"` | `"clean_minimal"` (no box, soft shadow), `"instagram_clean"`, `"reel_karaoke"`, `"cinema_yellow"` |
| `subtitle_y_pct` | float | `74` | Exact vertical placement `%` from top (`12..88`; `74` = IG Reels safe zone) |
| `subtitle_font` | string | `"bahnschrift"` | `"bahnschrift"`, `"segoe"`, `"georgia"`, `"calibri"`, `"candara"`, `"arial"` (all support `ă â î ș ț`) |
| `subtitle_color` | string | `"#FAF9F6"` | Hex RGB text color |
| `subtitle_size` | int | `46` | Font size in px at 1080p (`28..72`) |
| `subtitles` | array | `[]` | `[{"start_sec": 0.8, "end_sec": 2.0, "text": "Îmi faci poză?"}]` (optional per-cue `y_pct`, `font`, `color`, `size`, `style`) |
| `zoom_moments` | array | `[]` | Timed face emphasis punch-ins: `[{"start_sec": 2.9, "end_sec": 4.2, "scale": 1.3, "mode": "smooth"|"cut"}]` (auto-centers on detected face) |
| `fade_in_sec` / `fade_out_sec` | float | `0.0` | Optional smooth S-curve cinema fade-in from black at start and fade-out to black at end (e.g., `0.8` / `1.2`) |
| `loudnorm` | bool | `true` | Normalizes master stereo audio to `-14 LUFS` / `-1.5 dBTP` |
| `audio` | object | `null` | Optional music: `{"path": "...", "volume": 0.35, "duck_under_video_audio": true}` |
| `clips` | array | *(required)* | Ordered video/photo segments |

## Clip Object (`clips[]`)
| Field | Type | Default | Notes |
|---|---|---|---|
| `path` | string | *(required)* | Path to `.MP4` / `.MOV` / `.JPG` / `.HEIC` |
| `start_sec` | float | `0.0` | Trim in-point (seconds in source) |
| `duration_sec` | float | full | Trimmed source duration (seconds) |
| `speed` | float | `1.0` | `0.5` on 50fps clip → true optical 25fps slow-motion |
| `speed_ramp` | str/array | *(none)* | Smooth S-curve speed ramp (`"snap_in"`, `"snap_out"`, `"ramp_mid"`, or `[{"at_pct":0.0,"speed":1.0},{"at_pct":0.5,"speed":2.5},{"at_pct":0.8,"speed":0.5}]`) with 180° burst motion blur |
| `crop_scale` | float | `1.0` | True 4K lossless focal-length crop in FFmpeg (`flags=lanczos`, `CRF 11` cache) centered on `focus_xy` (`1.0` Wide, `1.16` Centered, `1.28` Medium, `1.40` Close-Up) |
| `eased_zoom` | str/obj | *(none)* | MKBHD-style smooth sub-pixel eased zoom + 180° motion blur: `"push_in"`, `"pull_out"`, `"snap_in"`, or `{"from_scale":1.0,"to_scale":1.18,"ease":"in_out","motion_blur":true}` |
| `volume` / `mute` | float/bool | `1.0` / `false` | Clip audio gain (`0.0..1.5`) |
| `fit_mode` | string | `"smart_crop"` | `"smart_crop"`, `"blur_pad"`, `"contain"` |
| `focus_xy` | `[x,y]`/`"auto"` | `"auto"` | Normalized focal center |
| `transition_to_next` | object | *(omit = hard cut)* | Pro Cinema Set only: omit or `"none"` (Hard Cut), `"dip_to_black"` (`0.6s`), `"crossfade"` (`0.55s`), `"luma_fade"` (`0.55s`), `"focus_rack"` (`0.50s`), or motivated `"whip_pan_right"` / `"whip_pan_left"` (`0.30s`) |
| `color_adjust` | object | *(inherits global)* | Optional per-clip tone override |

## Minimal Example (Sony a6700 9:16 25fps + Slow-Mo + Romanian Subtitles)
```json
{
  "resolution": "9:16",
  "fps": 25,
  "export_quality": "master_max",
  "encoder": "libx264",
  "crf": 15,
  "preset": "slow",
  "color_grade": "none",
  "color_adjust": { "brightness": 18, "contrast": 14, "shadows": 28, "highlights": -8, "clarity": 14 },
  "subtitle_style": "clean_minimal",
  "subtitle_y_pct": 74,
  "subtitle_font": "bahnschrift",
  "subtitle_color": "#FAF9F6",
  "subtitle_size": 46,
  "loudnorm": true,
  "subtitles": [
    { "start_sec": 0.8, "end_sec": 2.0, "text": "Îmi faci poză?" }
  ],
  "clips": [
    { "path": "D:/SonyCamera/05_12_2026/Video/C0004.MP4", "start_sec": 1.8, "duration_sec": 6.0, "speed": 1.0 },
    { "path": "D:/SonyCamera/05_12_2026/Video/C0005.MP4", "start_sec": 1.0, "duration_sec": 4.0, "speed": 0.5 }
  ]
}
```
