#!/usr/bin/env bash
# One-shot bootstrap for MacBook Air (Apple Silicon M5, 16 GB RAM, 512 GB SSD)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Local AI Video Studio — macOS Setup ==="

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it first:" >&2
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"' >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing native ARM64 ffmpeg (VideoToolbox + libx264)..."
  brew install ffmpeg
else
  echo "Found ffmpeg: $(command -v ffmpeg)"
fi

# Find Python >= 3.11 (avoid macOS system Python 3.9)
PY_BIN=""
for cand in /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    resolved="$(command -v "$cand")"
    if "$resolved" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY_BIN="$resolved"
      break
    fi
  fi
done

if [[ -z "$PY_BIN" ]]; then
  echo "Installing Python 3.12 via Homebrew..."
  brew install python@3.12
  PY_BIN="/opt/homebrew/bin/python3.12"
fi

echo "Using Python: $PY_BIN ($("$PY_BIN" --version))"

if [[ ! -d "$REPO_ROOT/.venv" ]]; then
  "$PY_BIN" -m venv "$REPO_ROOT/.venv"
fi

"$REPO_ROOT/.venv/bin/pip" install --upgrade pip
"$REPO_ROOT/.venv/bin/pip" install -r "$REPO_ROOT/requirements.txt"

chmod +x "$REPO_ROOT/studio" "$REPO_ROOT/tools/setup_mac.sh"

MEDIA_ROOT="${VIDEO_STUDIO_MEDIA_ROOT:-$HOME/SonyCamera}"
mkdir -p "$MEDIA_ROOT/EditateVideo" "$REPO_ROOT/projects" "$REPO_ROOT/exports" "$REPO_ROOT/models/sfx" "$REPO_ROOT/models/fonts" "$REPO_ROOT/models/matte_cache"

if [[ ! -f "$REPO_ROOT/studio_config.json" ]]; then
  cat > "$REPO_ROOT/studio_config.json" <<EOF
{
  "media_root": "$MEDIA_ROOT",
  "export_dir": "$MEDIA_ROOT/EditateVideo"
}
EOF
  echo "Created studio_config.json -> media_root=$MEDIA_ROOT"
fi

echo ""
echo "Running ./studio doctor ..."
"$REPO_ROOT/studio" doctor

echo ""
echo "Running test suite ..."
"$REPO_ROOT/.venv/bin/python" -m unittest discover -s "$REPO_ROOT/tests" -v

echo ""
echo "Setup complete! Optional assets to copy from Windows (git-ignored):"
echo "  1. models/sfx/mechanical_keyboard_real.wav -> $REPO_ROOT/models/sfx/"
echo "  2. segoeui.ttf & segoeuib.ttf -> ~/Library/Fonts/ (or $REPO_ROOT/models/fonts/)"
