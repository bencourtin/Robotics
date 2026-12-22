#!/bin/bash
# Entrena el residual en esta terminal y guarda el log. Uso: runs/entrenar.sh NOMBRE [opciones de gpu_ppo]
cd "$(dirname "$0")/.." && export PYTHONPATH=src
.venv-gpu/bin/python -u -W ignore -m robot_learning.crab.gpu_ppo --name "$@" 2>&1 | grep --line-buffered -v "^Module" | tee "runs/crab_gpu/$1.log"
