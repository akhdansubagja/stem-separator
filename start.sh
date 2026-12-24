#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "================================================================"
echo "  StemLab — Local Audio Stem Separator (macOS / Linux)"
echo "================================================================"
echo

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] python3 tidak ditemukan. Silakan instal Python 3.11-3.13 terlebih dahulu."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "[SETUP] Menjalankan setup otomatis sesuai hardware perangkat ini..."
  "$PYTHON_BIN" setup.py
fi

# Pastikan cache model tersimpan di dalam folder proyek ini
export TORCH_HOME="$PWD/models/torch"
export HF_HOME="$PWD/models/huggingface"
export HUGGINGFACE_HUB_CACHE="$PWD/models/huggingface/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

echo "[START] Menjalankan server di http://localhost:8000 ..."
echo "        Tekan Ctrl+C untuk menghentikan server."
echo

(
  sleep 2
  if command -v open >/dev/null 2>&1; then
    open "http://localhost:8000" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:8000" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
