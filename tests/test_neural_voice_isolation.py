import os
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "local-ai-video-studio", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from audio_engine import (
    SAMPLE_RATE,
    build_timeline_master_audio,
    build_voice_enhance_filter,
    decode_stereo_pcm,
    ensure_rnnoise_model,
    escape_ffmpeg_filter_path,
    process_voice_stem_ffmpeg,
)


class TestNeuralVoiceIsolation(unittest.TestCase):
    def test_rnnoise_model_present_and_filter_strings(self):
        m = ensure_rnnoise_model(allow_download=False)
        self.assertIsNotNone(m, "RNNoise model rnnoise_bd.rnnn should be cached locally")
        self.assertTrue(os.path.exists(m))

        f_ai = build_voice_enhance_filter("ai_studio", allow_download=False)
        self.assertIn("arnndn=", f_ai)
        self.assertIn("mix=0.82", f_ai)

        f_iso = build_voice_enhance_filter("voice_isolation", allow_download=False)
        self.assertIn("arnndn=", f_iso)
        self.assertIn("mix=0.95", f_iso)
        self.assertIn("afftdn=", f_iso)

        # Backwards compatibility
        self.assertNotIn("arnndn=", build_voice_enhance_filter("dji_studio"))
        self.assertIsNone(build_voice_enhance_filter(False))

    def test_neural_isolation_reduces_background_noise_floor(self):
        """Before/After benchmark: speech-like vocal burst + constant broadband room/fan noise.
        Verifies neural isolation dramatically lowers noise floor (dB) during silence while preserving speech."""
        rng = np.random.default_rng(123)
        dur = 3.0
        n = int(dur * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)

        # Constant broadband fan/room noise
        noise = rng.normal(0.0, 0.04, size=n).astype(np.float32)
        # Speech-like harmonic formant burst during [1.0s .. 2.0s]
        speech = np.zeros(n, dtype=np.float32)
        s0, s1 = int(1.0 * SAMPLE_RATE), int(2.0 * SAMPLE_RATE)
        ts = t[s0:s1]
        speech[s0:s1] = (
            0.22 * np.sin(2 * np.pi * 220 * ts)
            + 0.14 * np.sin(2 * np.pi * 440 * ts)
            + 0.08 * np.sin(2 * np.pi * 880 * ts)
        )
        noisy = np.clip(speech + noise, -0.95, 0.95).astype(np.float32)

        t0 = time.perf_counter()
        clean_l, clean_r = process_voice_stem_ffmpeg(noisy, noisy, "voice_isolation", sr=SAMPLE_RATE)
        elapsed = time.perf_counter() - t0

        self.assertEqual(clean_l.size, n)
        # Compare noise-floor RMS during silent tail [2.2s .. 2.9s]
        q0, q1 = int(2.2 * SAMPLE_RATE), int(2.9 * SAMPLE_RATE)
        rms_noise_before = float(np.sqrt(np.mean(noisy[q0:q1] ** 2)))
        rms_noise_after = float(np.sqrt(np.mean(clean_l[q0:q1] ** 2)))
        db_reduction = 20.0 * np.log10(max(rms_noise_before, 1e-8) / max(rms_noise_after, 1e-8))

        self.assertGreater(db_reduction, 10.0, f"Expected >10 dB noise floor reduction, got {db_reduction:.1f} dB")
        # Speech window must remain strong
        rms_speech_after = float(np.sqrt(np.mean(clean_l[s0 + 4000:s1 - 4000] ** 2)))
        self.assertGreater(rms_speech_after, 0.08, "Speech signal should be preserved")
        self.assertLess(elapsed, 3.0, f"RNNoise should run much faster than real-time (took {elapsed:.2f}s)")

    def test_voice_enhance_does_not_suppress_keyboard_sfx(self):
        """Verifies voice_enhance runs on voice stem BEFORE SFX mixing so keyboard clicks stay 100% identical."""
        with tempfile.TemporaryDirectory() as tmp:
            wav_off = os.path.join(tmp, "master_off.wav")
            wav_iso = os.path.join(tmp, "master_iso.wav")
            sfx_ev = [{"type": "mechanical_keyboard", "start_sec": 0.2, "duration_sec": 1.2, "volume": 0.7}]
            self.assertTrue(build_timeline_master_audio([], [], None, 2.0, wav_off, enable_sfx=False, sfx_events=sfx_ev, voice_enhance=False))
            self.assertTrue(build_timeline_master_audio([], [], None, 2.0, wav_iso, enable_sfx=False, sfx_events=sfx_ev, voice_enhance="voice_isolation"))
            l_off, _ = decode_stereo_pcm(wav_off, sr=SAMPLE_RATE)
            l_iso, _ = decode_stereo_pcm(wav_iso, sr=SAMPLE_RATE)
            rms_off = float(np.sqrt(np.mean(l_off ** 2)))
            rms_iso = float(np.sqrt(np.mean(l_iso ** 2)))
            self.assertGreater(rms_off, 0.005)
            self.assertAlmostEqual(rms_iso, rms_off, places=4, msg="Keyboard SFX must be untouched by voice isolation")


if __name__ == "__main__":
    unittest.main()
