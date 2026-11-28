#!/bin/bash
# Double-click (Mac) or run (Linux) to start the flyfly app.
cd "$(dirname "$0")" || exit 1
command -v uv >/dev/null || { echo "uv is not installed: curl -LsSf https://astral.sh/uv/install.sh | sh"; read -r; exit 1; }
uv run flyfly app
