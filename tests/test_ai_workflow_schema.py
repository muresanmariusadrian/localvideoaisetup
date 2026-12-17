import json
import os
import subprocess
import sys
import unittest

SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".agents", "skills", "local-ai-video-studio", "scripts")
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from ai_workflow import build_studio_schema


class TestSchemaAndCompactStdout(unittest.TestCase):
    def test_schema_json_and_text_token_budget(self):
        sc = build_studio_schema(as_text=False)
        self.assertIn("bw_fade", sc["transitions"])
        self.assertIn("polaroid", sc["picture_layouts"])
        self.assertIn("cinema", sc["bw_styles"])
        self.assertLess(len(json.dumps(sc, indent=2)), 1800)

        txt = build_studio_schema(as_text=True)
        self.assertIn("LOCAL AI VIDEO STUDIO", txt)
        self.assertIn("bw_fade", txt)
        # Plain text cheat sheet fits comfortably in ~250 tokens (< 1100 chars)
        self.assertLess(len(txt), 1100)

    def test_cli_schema_smoke(self):
        cli_script = os.path.join(SCRIPTS_DIR, "video_studio_cli.py")
        r1 = subprocess.run([sys.executable, cli_script, "schema"], capture_output=True, text=True, timeout=20)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        data = json.loads(r1.stdout)
        self.assertIn("alexandra_reel", data["presets"])
        self.assertIn("bw_fade", data["transitions"])

        r2 = subprocess.run([sys.executable, cli_script, "schema", "--text"], capture_output=True, text=True, timeout=20)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("Workflow:", r2.stdout)


if __name__ == "__main__":
    unittest.main()
