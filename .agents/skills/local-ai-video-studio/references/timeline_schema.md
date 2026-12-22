# Timeline JSON Schema — Compact Reference

Consumed by `video_studio_cli.py render --timeline <file.json> [--output <out.mp4>]` (output path is CLI-only — do not put `"output"` in JSON; defaults to `<MediaRoot>/EditateVideo/<name>.mp4`).

## Top-Level Fields
| Field | Type | Default | Notes |
|---|---|---|---|
| `preset` | string | *(none)* | Named studio preset from `references/presets.json`: `"alexandra_golden_slate"` *(default clean optical cinema look, zero flicker)*, `"alexandra_reel"`, `"alexandra_cinema_window"`, `"sony_cinema_reel"`, `"sony_4k_master"`. Merges defaults (including `color_adjust`) with any overrides below. |
| `resolution` | string | `"9:16"` | `"9:16"` (1080×1920), `"9:16_4k"`, `"4:5"`, `"1:1"`, `"16:9"`, `"4k"`, `"source"` |
| `fps` | int/str | `25` | `25` (Sony PAL), `50`, `60`, `"source"` |
| `export_quality` | string | `"master_max"` | `"master_max"` (x264 CRF 15, `slow`, max 80M, Level 5.1, AAC 320k) or `"instagram_max"` (x264 CRF 17, `medium`, max 18M, Level 4.1, AAC 192k) |
| `encoder` / `crf` / `x264_preset` | str/int/str | from profile | Override encoder (`"libx264"`, `"h264_amf"`, or `"h264_videotoolbox"`), CRF, or x264 preset (`"slow"`, `"medium"`, etc.) |
| `color_grade` | string | `"none"` | Keep `"none"` for pure Sony S-Cinetone |
| `color_adjust` | object | `{}` | `temperature`, `tint`, `brightness`, `contrast`, `saturation`, `highlights`, `shadows`, `clarity` (`-100..100`); `denoise` (`1..50` chroma-only, `>50` light luma), `sharpen` (`0..100` luma-only), `dehaze` (`0..100`); cinema look: `bloom` (`0..100`, Pro-Mist glow), `halation` (`0..100`), `vignette` (`0..100`, optional `vignette_midpoint`), `film_grain` (`0..100` animated luma-only 35mm grain), `lut_path` + `lut_strength` (`0..100`, 3D `.cube` LUT), `shadow_tint` / `highlight_tint` (`"cool_slate"`, `"cool_teal"`, `"emerald_subtle"`, `"warm_espresso"`, `"warm_cream"`, `"warm_gold"`, `"#RRGGBB"`, or `{"color":...,"strength":...}`) with `shadow_tint_strength` / `highlight_tint_strength`. Pass `{}` to clear preset defaults. |
| `fade_in_sec` / `fade_out_sec` | float | `0.0` | Smooth S-curve cinema fade-in/out from/to black |
| `bw_fade_in_sec` / `bw_fade_out_sec` | float | `0.0` | Smooth S-curve intro B&W-to-color bloom (`bw_fade_in_sec`) / outro color-to-B&W fade (`bw_fade_out_sec`). Optional `bw_style`: `"cinema"` (default), `"neutral"`, `"noir"`, `"silver"`, `"sepia"`. |
| `color_fades` | array | `[]` | Timed B&W color fade moments: `[{"start_sec": 3.0, "end_sec": 7.0, "mode": "to_bw_and_back"\|"color_to_bw"\|"bw_to_color", "fade_in_sec": 0.6, "fade_out_sec": 0.6, "bw_style": "cinema", "intensity": 1.0, "contrast": 0, "vignette": 0, "hold_after": false, "after_subtitles": false}]` |
| `pictures` | array | `[]` | First-class picture overlays (alias `image_overlays[]`) with EXIF auto-orientation & smart bounding: `[{"path": "photo.jpg", "start_sec": 2.0, "end_sec": 6.0, "layout": "top_card"\|"center_showcase"\|"pip_top_right"\|"pip_top_left"\|"pip_bottom_right"\|"pip_bottom_left"\|"split_top"\|"polaroid"\|"fullscreen", "x_pct": 50, "y_pct": 24, "width_pct": 78, "max_height_pct": 38, "aspect_ratio": "4:5", "fit_mode": "contain"\|"cover", "frame_style": "card"\|"clean"\|"border"\|"polaroid"\|"glass", "border_px": 0, "border_color": "#FFFFFF", "tilt_deg": 0, "caption": "...", "dim_background": 0.0, "animation": "pop_in"\|"fade"\|"slide_down"\|"slide_up"\|"slide_left"\|"slide_right"\|"zoom_in", "ken_burns": "in"\|"out", "z_order": "below_subtitles"\|"above_subtitles"}]` |
| `b_roll` | array | `[]` | Moving video B-roll overlays (alias `video_overlays[]`) composited over continuous A-roll dialogue (O(1)-frame streaming): `[{"path": "broll.mp4", "start_sec": 4.0, "end_sec": 7.5, "source_start_sec": 0.0, "speed": 1.0, "layout": "fullscreen"\|"pip_top_right"\|"pip_top_left"\|"pip_bottom_right"\|"pip_bottom_left"\|"split_top"\|"top_card", "fade_in_sec": 0.2, "fade_out_sec": 0.2, "volume": 0.0, "z_order": "below_subtitles"\|"above_subtitles"}]` |
| `loudnorm` | bool | `true` | Normalizes master stereo audio to `-14 LUFS` / `-1.5 dBTP` |
| `voice_enhance` | bool/str | `false` | Applied strictly to the dialogue voice stem before music/SFX: `"ai_studio"` (local RNNoise neural voice isolation mix=0.82 + studio EQ), `"voice_isolation"` (aggressive RNNoise mix=0.95 + `afftdn` for noisy rooms/streets), `true`/`"dji_studio"`, or `"subtle"` |
| `auto_reframe` | bool/str/obj | `false` | Dynamic YuNet face tracking + L1 optimal-path virtual-gimbal reframing (ideal for 16:9→9:16 moving subjects): `true`/`"track_face"`, `"gentle"`, `"dynamic"`, or `{"mode":"track_face","sample_stride":4}`. Can also be set per clip. |
| `stabilize` | bool/str/obj | `false` | Cinema L1 Optimal-Path optical stabilization (`true`/`"cinema"` = `1.10×`, `"gentle"` = `1.06×`, `"strong"` = `1.14×`, `"tripod"` = `1.12×` lock-down, or `{"mode":"cinema","crop_scale":1.10}`). Can also be set per clip. |
| `motion_blur` | bool/str/obj | `false` | Optical-flow directional motion blur for high-shutter footage (e.g. 50fps @ 1/500s → natural 180° look): `"subtle"` (90°), `true`/`"cinema"` (180°), `"strong"` (270°), `"dreamy"` (360°), or `{"shutter_angle":180,"samples":9,"quality":"cinema","occlusion_guard":true}`. Can also be set per clip. |
| `audio` | object | `null` | Optional music: `{"path": "...", "volume": 0.35, "duck_under_video_audio": true}` |
| `questions` | array | `[]` | High-level on-screen questions — auto-generates Georgia `typewriter_drop` header + voice mute + Cherry MX Blue keyboard SFX: `[{"start_sec": 0.42, "end_sec": 2.95, "text": "Ce facem pentru imunitate?"}]` (optional: `mute_voice`, `sfx`, `y_pct`, `size`, `font`, `type_duration_sec`, `sfx_offset_sec`, `sfx_volume`) |
| `subtitle_style` | string | `"clean_minimal"` | `"clean_minimal"` (no box, soft shadow), `"instagram_clean"`, `"reel_karaoke"`, `"cinema_yellow"` |
| `subtitle_y_pct` | float | `74` | Vertical placement `%` from top (`12..88`; `49–57` for Alexandra chest safe zone, `74` for Reels bottom) |
| `subtitle_font` | string | `"bahnschrift"` | `"segoe"`, `"bahnschrift"`, `"georgia"`, `"calibri"`, `"candara"`, `"arial"` (all support `ă â î ș ț`) |
| `subtitle_color` | string | `"#FAF9F6"` | Hex RGB text color |
| `subtitle_size` | int | `46` | Font size in px at 1080p (`28..120`) |
| `subtitle_max_lines` | int | `2` | Default max lines for spoken cues (`1` in `alexandra_reel`) |
| `subtitles_from` / `subtitles_srt` | string | *(none)* | Optional path to a `transcribe`/`analyze` JSON or `.srt` file to load cues without copying them into JSON |
| `subtitles` | array | `[]` | `[{"start_sec": 2.99, "end_sec": 4.35, "text": "Mâncăm sănătos"}]` (optional per-cue: `y_pct`, `font`, `color`, `size`, `style`, `max_lines`, `animation` (`"typewriter_drop"`/`"drop_from_top"`), `type_duration_sec`) |
| `audio_mutes` | array | `[]` | Manual voice mutes (auto-populated by `questions[]`): `[{"start_sec": 0.55, "end_sec": 2.98, "fade_sec": 0.08}]` |
| `sfx_events` | array | `[]` | Manual timed SFX (auto-populated by `questions[]`): `[{"type": "mechanical_keyboard", "start_sec": 0.35, "duration_sec": 2.35, "source_offset_sec": 0.04, "volume": 0.72}]` |
| `zoom_moments` | array | `[]` | Timed face emphasis punch-ins: `[{"start_sec": 2.9, "end_sec": 4.2, "scale": 1.3, "mode": "smooth"\|"cut"}]` |
| `clips` | array | *(required)* | Ordered video segments |

## Clip Object (`clips[]`)
| Field | Type | Default | Notes |
|---|---|---|---|
| `path` | string | *(required)* | Path to Sony `.MP4` / `.MOV` or still photo cutaway (`.jpg`/`.png`/`.webp` with EXIF auto-orientation) |
| `start_sec` | float | `0.0` | Trim in-point (seconds in source) |
| `duration_sec` | float | full | Trimmed source duration (seconds) |
| `speed` | float | `1.0` | `0.5` on 50fps clip → true optical 25fps slow-motion |
| `speed_ramp` | str/array | *(none)* | `"snap_in"`, `"snap_out"`, `"ramp_mid"`, or `[{"at_pct":0.0,"speed":1.0},...]` |
| `crop_scale` | float | `1.0` | Lossless 4K focal-length crop in FFmpeg (`flags=lanczos`) centered on `focus_xy` (`1.0` Wide, `1.16` Centered, `1.28` Medium, `1.40` Close-Up) |
| `eased_zoom` | str/obj | *(none)* | Smooth sub-pixel zoom + 180° motion blur: `"push_in"`, `"pull_out"`, `"snap_in"`, or `{"from_scale":1.0,"to_scale":1.18,"ease":"in_out","motion_blur":true}` |
| `volume` / `mute` | float/bool | `1.0` / `false` | Clip audio gain (`0.0..1.5`) |
| `j_cut_sec` / `l_cut_sec` | float | `0.0` | Audio overlap across cuts: `j_cut_sec` leads incoming clip's audio earlier over previous clip; `l_cut_sec` trails outgoing clip's audio past the visual cut |
| `auto_reframe` | bool/str/obj | *(inherits global)* | Per-clip dynamic YuNet + L1 face-tracking reframe (`"track_face"`, `"gentle"`, `"dynamic"`) |
| `fit_mode` | string | `"smart_crop"` | `"smart_crop"`, `"blur_pad"`, `"contain"` |
| `focus_xy` | `[x,y]`/`"auto"` | `"auto"` | Normalized focal center |
| `transition_to_next` | object | *(omit = hard cut)* | Curated Cinema Set: omit/`"none"` (Hard Cut), `"dip_to_black"` (`0.32–0.60s`), `"crossfade"` (`0.55s`), `"luma_fade"` (`0.55s`), `"focus_rack"` (`0.36–0.50s`), `"zoom_in"` (`0.40–0.55s`), `"bw_fade"` (`0.65s` color→B&W dissolve→color), `"whip_pan_right"` / `"whip_pan_left"` (`0.30s`) |
| `color_adjust` | object | *(inherits global)* | Optional per-clip tone overrides merged on top of top-level `color_adjust` (pass `{}` to clear) |
| `bw_fade` | str/obj | *(none)* | Optional per-clip B&W color fade: `"to_bw"`, `"from_bw"`, `"in_out"`, `"full"`, or `{"mode":"color_to_bw"\|"bw_to_color"\|"to_bw_and_back","fade_in_sec":0.6,"fade_out_sec":0.6,"bw_style":"cinema","intensity":1.0}` |
| `stabilize` | bool/str/obj | *(inherits global)* | Optional per-clip Cinema L1 optical stabilization (`"cinema"`, `"gentle"`, `"strong"`, `"tripod"`, or `{"mode":"cinema","crop_scale":1.10}`) |
| `motion_blur` | bool/str/obj | *(inherits global)* | Optional per-clip optical-flow motion blur (`"subtle"`, `"cinema"`, `"strong"`, `"dreamy"`, or `{"shutter_angle":180,"samples":9,"quality":"cinema","occlusion_guard":true}`) |
| `layers` | array | `[]` | Multi-clone / masked video layers stacked on top of this base clip in lockstep. Each layer: `{"path":"...", "start_sec":0, "delay_sec":0.0, "hold_first_frame":true, "hold_last_frame":true, "mask":"center_third" \| {"type":"vertical_strip"\|"horizontal_strip"\|"rect"\|"polygon"\|"ellipse"\|"ai_subject", "x_range":[0.33,0.67], "feather_px":28}, "auto_align":true, "match_exposure":true, "mute":true}`. Presets: `"left_third"`, `"center_third"`, `"right_third"`, `"left_half"`, `"right_half"`, `"top_half"`, `"bottom_half"`, `"ai_subject"` (cached BiRefNet foreground matting). |

## Minimal Example (Preset + On-Screen Question + Multi-Focal Cuts)
```json
{
  "preset": "alexandra_golden_slate",
  "questions": [
    { "start_sec": 0.42, "end_sec": 2.95, "text": "Ce facem pentru susținerea imunității?" }
  ],
  "subtitles": [
    { "start_sec": 2.99, "end_sec": 4.35, "text": "Mâncăm sănătos" },
    { "start_sec": 4.35, "end_sec": 5.45, "text": "și diversificat." }
  ],
  "clips": [
    { "path": "D:/SonyCamera/09_12_2026/Video/C0023.MP4", "start_sec": 29.0, "duration_sec": 11.75, "crop_scale": 1.0, "focus_xy": [0.48, 0.42], "transition_to_next": { "type": "dip_to_black", "duration_sec": 0.32 } },
    { "path": "D:/SonyCamera/09_12_2026/Video/C0023.MP4", "start_sec": 67.0, "duration_sec": 9.55, "crop_scale": 1.16, "focus_xy": [0.48, 0.42] }
  ]
}
```
