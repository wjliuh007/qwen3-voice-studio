#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ -n "${QWEN_PYTHON:-}" ]; then
  PY="$QWEN_PYTHON"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x "../.venv/bin/python" ]; then
  PY="$(cd .. && pwd)/.venv/bin/python"
elif [ -x "$HOME/AI/QwenAudio/.venv/bin/python" ]; then
  PY="$HOME/AI/QwenAudio/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi
"$PY" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("mlx_audio") else 1)' || {
  echo "当前 Python 未安装 MLX-Audio: $PY" >&2
  echo '请先激活已安装 MLX-Audio 的虚拟环境，或设置 QWEN_PYTHON=/绝对路径/bin/python。' >&2
  exit 1
}
exec "$PY" server.py "$@"
