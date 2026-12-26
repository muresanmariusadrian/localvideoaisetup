# Timeline JSON Schema — Compact Reference

Consumed by `./studio render --timeline <file.json> [--output <out.mp4>]` (do not put `"output"` in JSON). Run `./studio schema --text` for live enums.

## Top-Level Fields
| Field | Default | Notes |
|---|---|---|
| `preset` | *(none)* | `alexandra_golden_slate`, `alexandra_reel`, `alexandra_cinema_window`, `sony_cinema_reel`, `sony_4k_master` |
| `resolution` / `fps` | `"9:16"` / `25` | Res: `9:16`, `9:16_4k`, `4:5`, `1:1`, `16:9`, `4k`, `source`. FPS: `25`, `50`, `60`, `source` |
| `export_quality` | `"master_max"` | `master_max` (CRF 15, `slow`, 80M, L5.1, AAC 320k) or `instagram_max` (CRF 17, `slow`, 15M, `aq-mode=3`, L4.1, AAC 192k) |
| `encoder` / `crf` / `x264_preset` | profile | Optional overrides (`libx264`, `h264_amf`, `h264_videotoolbox`) |
| `color_grade` / `color_adjust` | `"none"` / `{}` | Keep `color_grade: "none"` for S-Cinetone. `color_adjust`: `temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity` (`-100..100`); `denoise` (`1..50` chroma-only), `sharpen`, `dehaze`, `bloom`, `halation`, `vignette`, `vignette_midpoint`, `film_grain` (`0..100`), `lut_path`, `lut_strength`, `shadow_tint`/`highlight_tint` (`cool_slate`, `cool_teal`, `warm_cream`, `warm_gold`, `#RRGGBB`) + `*_strength`, `skin_protect` (`0..100`). Pass `{}` to clear preset defaults. |
| `fade_in_sec` / `fade_out_sec` | `0.0` | S-curve fade from/to black |
| `bw_fade_in_sec` / `bw_fade_out_sec` / `color_fades` | `0.0` / `[]` | B&W fades (`bw_style`: `cinema`, `neutral`, `noir`, `silver`, `sepia`). `color_fades[]`: `{start_sec, end_sec, mode, fade_in_sec, fade_out_sec, bw_style, intensity}` |
| `pictures` | `[]` | EXIF-safe photo overlays: `{path, start_sec, end_sec, layout, x_pct, y_pct, width_pct, max_height_pct, fit_mode, frame_style, tilt_deg, caption, dim_background, animation, ken_burns, z_order}` |
| `b_roll` | `[]` | Streaming video cutaways (auto HDR-tonemapped): `{path, start_sec, end_sec, source_start_sec, speed, layout, fade_in_sec, fade_out_sec, volume, z_order}` |
| `loudnorm` / `voice_enhance` | `true` / `false` | Two-pass linear `-14 LUFS / -1.5 dBTP`. `voice_enhance` (voice stem only): `ai_studio`, `voice_isolation`, `dji_studio`, `subtle` |
| `auto_reframe` / `stabilize` / `motion_blur` | `false` | Global or per-clip. Reframe: `track_face`, `gentle`, `dynamic`. Stabilize: `cinema`, `gentle`, `strong`, `tripod`. Motion blur: `subtle`, `cinema`, `strong`, `dreamy` |
| `audio` | `null` | Music bed: `{path, volume: 0.35, duck_under_video_audio: true}` |
| `questions` | `[]` | `[{start_sec, end_sec, text}]` → auto Georgia `typewriter_drop` + voice mute + Cherry MX Blue SFX |
| `subtitles` / `subtitles_from` | `[]` | `[{start_sec, end_sec, text}]` + `subtitle_style`, `subtitle_y_pct`, `subtitle_font`, `subtitle_color`, `subtitle_size`, `subtitle_max_lines` |
| `export_cover` / `cover_*` | bool/str | `false` | `export_cover`, `cover_time_sec`, `cover_top_text` (black `+3°` banner), `cover_bottom_lines` (1–2 `#144D2E` green lines) |
| `audio_mutes` / `sfx_events` / `zoom_moments` | `[]` | Manual overrides (`audio_mutes`: `[{start_sec, end_sec, fade_sec, room_tone_db: -54, hard_zero: false}]`; `zoom_moments`: `[{start_sec, end_sec, scale, mode: "smooth"\|"cut"}]`) |
| `clips` | *(required)* | Ordered video/photo segments |

## Clip Object (`clips[]`)
- `path` *(required)*, `start_sec` (`0.0`), `duration_sec`, `speed` (`1.0`), `speed_ramp` (`snap_in`, `snap_out`, `ramp_mid`, or curve)
- `crop_scale` (`1.0..2.2` lossless 4K Lanczos), `focus_xy` (`[x,y]` or `"auto"`), `fit_mode` (`smart_crop`, `blur_pad`, `contain`), `eased_zoom` (`push_in`, `pull_out`, `snap_in`)
- `volume` (`1.0`), `mute` (`false`), `j_cut_sec` (`0.0`), `l_cut_sec` (`0.0`)
- `transition_to_next`: omit for hard cut, or `{type, duration_sec}` (`dip_to_black`, `crossfade`, `luma_fade`, `focus_rack`, `zoom_in`, `bw_fade`, `whip_pan_right`/`left`)
- Per-clip overrides: `color_adjust`, `bw_fade`, `auto_reframe`, `stabilize`, `motion_blur`
- `layers[]`: tripod/multi-clone overlays `{path, start_sec, delay_sec, mask, auto_align, match_exposure, mute}` (`mask`: `left_third`, `center_third`, `right_third`, `left_half`, `right_half`, `top_half`, `bottom_half`, `ai_subject`, or geometry dict)

## Minimal Example
```json
{
  "preset": "alexandra_golden_slate",
  "questions": [{ "start_sec": 0.42, "end_sec": 2.95, "text": "Ce facem pentru imunitate?" }],
  "subtitles": [{ "start_sec": 2.99, "end_sec": 4.35, "text": "Mâncăm sănătos" }],
  "clips": [
    { "path": "D:/SonyCamera/09_12_2026/Video/C0023.MP4", "start_sec": 29.0, "duration_sec": 11.75, "crop_scale": 1.0, "focus_xy": [0.48, 0.42] },
    { "path": "D:/SonyCamera/09_12_2026/Video/C0023.MP4", "start_sec": 67.0, "duration_sec": 9.55, "crop_scale": 1.16, "focus_xy": [0.48, 0.42] }
  ]
}
```
