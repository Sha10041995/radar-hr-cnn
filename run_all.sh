#!/usr/bin/env bash
# Full reproduction: preprocessing, training, controls, ablations, analyses and figures.
set -euo pipefail
cd "$(dirname "$0")/src"
python test_dsp_synthetic.py
python build_windows.py ../data/extracted
python train.py --tag cnn_all
python evaluate.py cnn_all
python train.py --tag ctrl_shuffled --shuffle-labels --max-folds 3
python train.py --channels 2 --tag abl_disp
python train.py --channels 0 --tag abl_pulse
python train.py --channels 1 --tag abl_hs
python train.py --channels 0,1 --tag abl_pulse_hs
python analysis_extra.py
python make_tables.py
python stats_cost.py
python fig_paper.py cnn_all
python fig_graphical_abstract.py cnn_all
