#!/bin/bash
# Entrena el residual en esta terminal y guarda el log. Uso: runs/entrenar.sh NOMBRE [opciones de gpu_ppo]
cd "$(dirname "$0")/.." && export PYTHONPATH=src
V=.venv-gpu; [[ " $* " == *" --cfg v24 "* ]] && V=.venv-v24      # el v24 usa MJX, en su propio entorno
$V/bin/python -u -W ignore -m robot_learning.crab.gpu_ppo --name "$@" 2>&1 | grep --line-buffered -v "^Module" | tee "runs/crab_gpu/$1.log"
