import os
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from audio_engine import measure_audio_loudness_ebur128
from media_ingest import get_ffmpeg_exe
from video_studio_cli import run_validation


def _make_test_mp4(out_path, audio_filter=None, duration_sec=2.0):
    ff = get_ffmpeg_exe()
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x406080:s=320x180:r=25:d={duration_sec}",
    ]
    if audio_filter:
        cmd += ["-f", "lavfi", "-i", audio_filter, "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-shortest", out_path]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)


class TestAudioLoudnessAndClippingQC(unittest.TestCase):
    def test_clean_minus14_lufs_clip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = os.path.join(tmpdir, "clean_14lufs.mp4")
            # Generate 1kHz sine normalized to -14 LUFS / -1.5 dBTP
            _make_test_mp4(
                mp4,
                audio_filter="sine=frequency=440:sample_rate=48000:duration=2.5,loudnorm=I=-14:TP=-1.5:LRA=7",
                duration_sec=2.5,
            )
            qc = measure_audio_loudness_ebur128(mp4)
            self.assertIsNotNone(qc["integrated_lufs"])
            self.assertIsNotNone(qc["true_peak_dbtp"])
            self.assertAlmostEqual(qc["integrated_lufs"], -14.0, delta=2.0)
            self.assertLessEqual(qc["true_peak_dbtp"], -0.1)
            self.assertFalse(qc["audio_clipped"])

            report = run_validation(mp4)
            self.assertTrue(report["passed"])
            self.assertFalse(report["metrics"]["audio_clipped"])
            self.assertAlmostEqual(report["metrics"]["integrated_lufs"], qc["integrated_lufs"], places=2)
            self.assertAlmostEqual(report["metrics"]["true_peak_dbtp"], qc["true_peak_dbtp"], places=2)

    def test_clipped_audio_detected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = os.path.join(tmpdir, "clipped.mp4")
            # Hard-clipped hot signal (sine starts at -18 dBFS; +24dB overdrive -> clipped > 0 dBTP)
            _make_test_mp4(
                mp4,
                audio_filter="sine=frequency=440:sample_rate=48000:duration=2.0,volume=24dB",
                duration_sec=2.0,
            )
            report = run_validation(mp4)
            self.assertTrue(report["has_audio"])
            self.assertIsNotNone(report["metrics"]["true_peak_dbtp"])
            self.assertGreater(report["metrics"]["true_peak_dbtp"], -0.1)
            self.assertTrue(report["metrics"]["audio_clipped"])
            self.assertTrue(any("clipping" in r.lower() for r in report["recommendations"]))

    def test_silent_video_without_audio_stream_and_digital_silence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            no_aud = os.path.join(tmpdir, "no_audio.mp4")
            _make_test_mp4(no_aud, audio_filter=None, duration_sec=1.5)
            rep_no_aud = run_validation(no_aud)
            self.assertFalse(rep_no_aud["has_audio"])
            self.assertIsNone(rep_no_aud["metrics"]["integrated_lufs"])
            self.assertIsNone(rep_no_aud["metrics"]["true_peak_dbtp"])
            self.assertFalse(rep_no_aud["metrics"]["audio_clipped"])

            dig_sil = os.path.join(tmpdir, "digital_silence.mp4")
            _make_test_mp4(dig_sil, audio_filter="anullsrc=r=48000:cl=stereo:d=1.5", duration_sec=1.5)
            rep_sil = run_validation(dig_sil)
            self.assertTrue(rep_sil["has_audio"])
            self.assertIsNone(rep_sil["metrics"]["true_peak_dbtp"])
            self.assertFalse(rep_sil["metrics"]["audio_clipped"])


if __name__ == "__main__":
    unittest.main()
