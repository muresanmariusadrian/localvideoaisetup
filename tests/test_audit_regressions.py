import json
import os
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
for _p in (SCRIPTS_DIR, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from media_ingest import inspect_media, normalize_video_clip, build_hdr_tonemap_filter, get_ffmpeg_exe
from audio_engine import (
    _build_atempo_chain,
    decode_stereo_pcm,
    measure_audio_loudness_ebur128,
    unload_whisper_models,
)
from transitions_and_fx import apply_color_adjust, has_active_color_adjust
from ai_workflow import (
    build_auto_draft_timeline,
    check_timeline,
    edit_hook_phrase,
    edit_ripple_cut_range,
    find_phrase_in_timeline,
)
from look_matcher import build_golden_look
import video_studio_cli as vcli
import generate_alexandra_cover as cover_gen


def _gen_ffmpeg_clip(out_path, width=320, height=180, fps=25, dur=2.0, pix_fmt="yuv420p", extra_v=None, with_audio=False):
    ff = get_ffmpeg_exe()
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={dur}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", pix_fmt, "-preset", "ultrafast"]
    if extra_v:
        cmd += list(extra_v)
    if with_audio:
        cmd += ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    cmd += [out_path]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


class TestAuditRegressions(unittest.TestCase):
    def test_sony_10bit_422_sdr_not_hdr_and_normalizes_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "sony_10bit.mp4")
            _gen_ffmpeg_clip(
                src, width=320, height=180, fps=25, dur=1.2, pix_fmt="yuv422p10le",
                extra_v=["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"],
            )
            meta = inspect_media(src, detect_focus=False)
            self.assertFalse(meta["is_hdr"], "Sony 10-bit BT.709 S-Cinetone must not be misclassified as HDR")
            norm = os.path.join(td, "norm.mp4")
            normalize_video_clip(src, norm, 180, 320, target_fps=25, encoder="libx264")
            out_meta = inspect_media(norm, detect_focus=False)
            self.assertEqual((out_meta["width"], out_meta["height"]), (180, 320))
            self.assertIn("yuv420p", out_meta["raw_video_stream"])

    def test_iphone_hdr_tonemap_and_slowmo_duration_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            src_hdr = os.path.join(td, "iphone_hdr.mp4")
            _gen_ffmpeg_clip(
                src_hdr, width=320, height=180, fps=50, dur=2.0, pix_fmt="yuv420p10le",
                extra_v=["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"],
                with_audio=True,
            )
            meta = inspect_media(src_hdr, detect_focus=False)
            self.assertTrue(meta["is_hdr"])
            self.assertTrue(bool(build_hdr_tonemap_filter()))

            # 1.0s source at 0.5x slow-mo must produce ~2.0s (~50 frames at 25fps), NOT truncated to 1.0s
            norm_slow = os.path.join(td, "norm_slow.mp4")
            normalize_video_clip(
                src_hdr, norm_slow, 180, 320, target_fps=25,
                start_sec=0.0, duration_sec=1.0, speed_factor=0.5, encoder="libx264",
            )
            cap = cv2.VideoCapture(norm_slow)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertGreaterEqual(n_frames, 45, f"0.5x slow-mo of 1.0s clip truncated to {n_frames} frames")

            # Audio slow-mo 0.5x of 1.0s must yield ~2.0s PCM
            l_pcm, r_pcm = decode_stereo_pcm(src_hdr, sr=48000, start_sec=0.0, duration_sec=1.0, speed_factor=0.5)
            self.assertIsNotNone(l_pcm)
            self.assertGreaterEqual(l_pcm.size, int(1.85 * 48000))
            self.assertIn("atempo=0.5", _build_atempo_chain(0.25))
            self.assertIn("atempo=2.0", _build_atempo_chain(3.0))

    def test_instagram_export_compliance_bt709_faststart_lufs(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "voiced.mp4")
            _gen_ffmpeg_clip(src, width=320, height=180, fps=25, dur=2.4, with_audio=True)
            tl_path = os.path.join(td, "tl.json")
            out_mp4 = os.path.join(td, "ig_out.mp4")
            tl = {
                "preset": "alexandra_golden_slate",
                "resolution": "9:16_preview",
                "fps": 25,
                "export_quality": "instagram_max",
                "loudnorm": True,
                "fade_in_sec": 0.0,
                "fade_out_sec": 0.0,
                "clips": [{"path": src, "start_sec": 0.0, "duration_sec": 2.0}],
            }
            with open(tl_path, "w", encoding="utf-8") as f:
                json.dump(tl, f)

            import argparse
            vcli.cmd_render(argparse.Namespace(
                timeline=tl_path, output=out_mp4, preview=False, cover=False,
                around=None, window=2.5, quality_profile="instagram_max", full=False,
            ))
            self.assertTrue(os.path.isfile(out_mp4))
            # Verify no orphaned .video_only.mp4 next to output
            self.assertFalse(os.path.exists(out_mp4 + ".video_only.mp4"))

            meta = inspect_media(out_mp4, detect_focus=False)
            self.assertIn("yuv420p", meta["raw_video_stream"])
            self.assertIn("bt709", meta["raw_video_stream"].lower())

            # Verify +faststart (moov atom appears before mdat atom)
            with open(out_mp4, "rb") as f:
                head = f.read(65536)
            moov_i = head.find(b"moov")
            mdat_i = head.find(b"mdat")
            self.assertTrue(moov_i != -1 and (mdat_i == -1 or moov_i < mdat_i), "MP4 missing +faststart moov-before-mdat")

            qc = measure_audio_loudness_ebur128(out_mp4)
            self.assertFalse(qc["audio_clipped"])
            self.assertIsNotNone(qc["integrated_lufs"])
            self.assertGreater(qc["integrated_lufs"], -18.0)
            self.assertLess(qc["integrated_lufs"], -10.5)

    def test_dehaze_no_uint16_highlight_solarization_and_split_tone_zero(self):
        bright = np.full((120, 120, 3), 235, dtype=np.uint8)
        bright[:30, :30] = 20  # dark corner so dark channel is non-uniform
        out = apply_color_adjust(bright, {"dehaze": 100})
        self.assertGreater(float(np.mean(out[40:, 40:])), 180.0, "Dehaze wrapped/solarized bright highlights")

        self.assertFalse(has_active_color_adjust({"shadow_tint": "cool_teal", "shadow_tint_strength": 0}))
        self.assertTrue(has_active_color_adjust({"shadow_tint": "cool_teal"}))

    def test_hard_cut_spans_no_drift_and_words_ripple_sync(self):
        tl = {
            "preset": "alexandra_golden_slate",
            "clips": [
                {"path": "a.mp4", "start_sec": 0.0, "duration_sec": 3.0},
                {"path": "a.mp4", "start_sec": 3.0, "duration_sec": 3.0},
                {"path": "a.mp4", "start_sec": 6.0, "duration_sec": 3.0},
            ],
            "subtitles": [
                {
                    "start_sec": 0.5, "end_sec": 2.0, "text": "Salut prieteni",
                    "words": [
                        {"word": "Salut", "start_sec": 0.5, "end_sec": 1.1},
                        {"word": "prieteni", "start_sec": 1.2, "end_sec": 2.0},
                    ],
                },
                {
                    "start_sec": 4.0, "end_sec": 5.5, "text": "Vitamina D",
                    "words": [
                        {"word": "Vitamina", "start_sec": 4.0, "end_sec": 4.8},
                        {"word": "D", "start_sec": 4.9, "end_sec": 5.5},
                    ],
                },
            ],
        }
        spans, trans, total = vcli.compute_timeline_spans(tl)
        self.assertEqual(total, 9.0)
        self.assertEqual(len(trans), 0)
        self.assertEqual(spans[1]["start_sec"], 3.0)
        self.assertEqual(spans[2]["start_sec"], 6.0)

        # Ripple cut [1.0, 2.0] -> second cue and its words[] must shift left by 1.0s to [3.0, 4.5]
        edit_ripple_cut_range(tl, 1.0, 2.0)
        cue2 = tl["subtitles"][-1]
        self.assertAlmostEqual(cue2["start_sec"], 3.0, places=2)
        self.assertAlmostEqual(cue2["words"][0]["start_sec"], 3.0, places=2)

        # Hook phrase "Vitamina D" -> hook_subs words[] start near 0.0, and occurrence=2 finds body copy
        edit_hook_phrase(tl, "Vitamina D", pad_sec=0.05, transition="none")
        hook_cue = tl["subtitles"][0]
        self.assertLess(hook_cue["words"][0]["start_sec"], 0.5)
        m2 = find_phrase_in_timeline(tl, "Vitamina D", occurrence=2)
        self.assertGreater(m2["start_sec"], 2.0)

    def test_default_preset_and_unknown_preset_check(self):
        tl, _ = build_auto_draft_timeline("clip.mp4", duration_sec=5.0, silences=[], cues=[])
        self.assertEqual(tl["preset"], "alexandra_golden_slate")

        bad_tl = {"preset": "nonexistent_preset_xyz", "clips": [{"path": "missing.mp4", "duration_sec": 2.0}]}
        rep = check_timeline(bad_tl, resolve_fn=vcli.resolve_timeline_presets_and_questions)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("nonexistent_preset_xyz" in e for e in rep["errors"]))

    def test_optical_look_matcher_and_cover_video_overflow(self):
        with tempfile.TemporaryDirectory() as td:
            raw_img = np.full((320, 180, 3), (95, 110, 125), dtype=np.uint8)
            ref_img = np.full((320, 180, 3), (105, 130, 165), dtype=np.uint8)
            raw_p = os.path.join(td, "raw.jpg")
            ref_p = os.path.join(td, "ref.jpg")
            cmp_p = os.path.join(td, "cmp.jpg")
            cv2.imwrite(raw_p, raw_img)
            cv2.imwrite(ref_p, ref_img)

            res = build_golden_look(
                source_path=raw_p,
                reference_path=ref_p,
                output_cube_path=os.path.join(td, "unused.cube"),
                compare_jpg_path=cmp_p,
                optical_only=True,
            )
            self.assertEqual(res["mode"], "optical_only")
            self.assertNotIn("subject_relight", res["color_adjust"])
            self.assertTrue(os.path.isfile(cmp_p))

            # Cover generator on MP4 with ultra-long text (must auto-fit, no ValueError, no leftover .raw_frame.jpg)
            vid_p = _gen_ffmpeg_clip(os.path.join(td, "v.mp4"), width=270, height=480, fps=25, dur=1.0)
            cov_p = os.path.join(td, "cover.jpg")
            cover_gen.generate_cover(
                vid_p, cov_p,
                top_text="SUB LUPA FARMACISTULUI CU TEXT FOARTE LUNG PENTRU TEST",
                bottom_lines=["GHID COMPLET PENTRU IMUNITATEA TA DE ZI CU ZI"],
                timestamp_sec=0.2,
                center_y_pct=92.0,
            )
            self.assertTrue(os.path.isfile(cov_p))
            self.assertFalse(os.path.exists(cov_p + ".raw_frame.jpg"))

    def test_prune_cache_and_unload_whisper(self):
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "a.mp4")
            with open(f1, "wb") as f:
                f.write(b"\x00" * 4096)
            res = vcli._prune_cache_dir(td, max_bytes=1024, max_age_days=14, remove_all=False)
            self.assertEqual(res["removed_files"], 1)
            self.assertFalse(os.path.exists(f1))
        unload_whisper_models()

    def test_storyboard_subtitles_from_and_unknown_preset_and_aliases(self):
        from ai_workflow import render_timeline_storyboard
        from transitions_and_fx import build_image_overlay_plate, build_subtitle_plate
        import transitions_and_fx as tfx

        with tempfile.TemporaryDirectory() as td:
            vid = _gen_ffmpeg_clip(os.path.join(td, "clip.mp4"), width=240, height=426, fps=25, dur=2.0)
            subs_json = os.path.join(td, "subs.json")
            with open(subs_json, "w", encoding="utf-8") as f:
                json.dump({"cues": [{"start_sec": 0.2, "end_sec": 1.6, "text": "Salut România"}]}, f)

            # Storyboard with subtitles_from (verifies `import json` in ai_workflow)
            tl = {
                "preset": "alexandra_golden_slate",
                "subtitles_from": subs_json,
                "clips": [{"path": vid, "start_sec": 0.0, "duration_sec": 1.8}],
            }
            sb_jpg = os.path.join(td, "sb.jpg")
            res = render_timeline_storyboard(
                tl, sb_jpg, num_frames=4,
                resolve_fn=vcli.resolve_timeline_presets_and_questions,
                resolve_res_fn=vcli.resolve_resolution,
            )
            self.assertTrue(os.path.isfile(sb_jpg))
            self.assertEqual(res["frames_rendered"], 4)

            # Storyboard with unknown preset must raise ValueError (not NameError)
            with self.assertRaises(ValueError):
                render_timeline_storyboard(
                    {"preset": "does_not_exist_99", "clips": [{"path": vid, "duration_sec": 1.0}]},
                    sb_jpg, num_frames=2, resolve_fn=vcli.resolve_timeline_presets_and_questions,
                )

            # Legacy transition alias & case-insensitive x264 preset accepted by check_timeline
            tl_alias = {
                "preset": "Slow",
                "clips": [
                    {"path": vid, "duration_sec": 1.5, "speed": 0.5, "transition_to_next": {"type": "bw_dissolve", "duration_sec": 0.5}},
                    {"path": vid, "duration_sec": 1.5},
                ],
            }
            chk = check_timeline(tl_alias, resolve_fn=vcli.resolve_timeline_presets_and_questions)
            self.assertTrue(chk["passed"], f"Unexpected check errors: {chk['errors']}")
            spans, trans, total = vcli.compute_timeline_spans(tl_alias)
            self.assertAlmostEqual(spans[0]["duration_sec"], 3.0, places=2)
            self.assertEqual(len(trans), 1)

            # Shared plate cache byte-budget stays consistent across subtitle + image overlays
            img_p = os.path.join(td, "pic.jpg")
            cv2.imwrite(img_p, np.full((120, 120, 3), 140, dtype=np.uint8))
            build_subtitle_plate(320, 568, "Test subtitrare lungă pe un rând", style="clean_minimal", max_lines_override=1)
            build_image_overlay_plate(320, 568, img_p)
            self.assertGreater(tfx._SUBTITLE_PLATE_CACHE_BYTES, 0)


if __name__ == "__main__":
    unittest.main()
