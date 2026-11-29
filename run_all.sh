#!/usr/bin/env bash
# Reproduces all tables and Figs 1-5 from the Zenodo dataset extracted into data/
set -euo pipefail; cd "$(dirname "$0")"
python analysis/02_analysis.py --data data/tables --tables results/tables --logs results/logs
python analysis/03_figures.py --data data/tables --tables results/tables --figures results/figures --images data/images
