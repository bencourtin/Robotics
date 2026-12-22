#!/bin/bash
# Visor en vivo de la política. Uso: runs/ver_en_vivo.sh NOMBRE [--nivel 0-9] [--reservados]
cd "$(dirname "$0")/.." && export PYTHONPATH=src
.venv-gpu/bin/python -u -W ignore -m robot_learning.crab.live_view --name "$@" 2>&1 | grep --line-buffered -v "^Module" | tee runs/crab_gpu/visor.log
