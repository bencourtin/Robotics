#!/bin/bash
# Ver el hexápodo v24 mientras aprende. Uso: runs/ver_v24.sh NOMBRE
cd "$(dirname "$0")/.." && PYTHONPATH=src exec .venv-v24/bin/python -u -W ignore src/robot_learning/crab/v24_view.py "$@"
