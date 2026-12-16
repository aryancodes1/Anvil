#!/bin/bash
# macOS double-click launcher: pick a project folder, and Anvil opens it in your browser.
# Copy this file to your Desktop if you like; it finds Anvil on your PATH or in this repo's .venv.
HERE="$(cd "$(dirname "$0")" && pwd -P)"
ANVIL="$(command -v anvil || true)"
for c in "$HERE/../.venv/bin/anvil" "$HOME/.local/bin/anvil"; do [ -z "$ANVIL" ] && [ -x "$c" ] && ANVIL="$c"; done
[ -z "$ANVIL" ] && { echo "anvil not found: run 'pip install -e .' in the repo first"; read -r; exit 1; }
DIR=$(osascript -e 'POSIX path of (choose folder with prompt "Open which project in Anvil?")' 2>/dev/null) || exit 0
cd "$DIR" && exec "$ANVIL" --ui
