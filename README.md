# Contactless heart-rate estimation from 24 GHz CW radar with a compact CNN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24665251.svg)](https://doi.org/10.5281/zenodo.24665251)

Code accompanying the manuscript

> S. Abdukarimov, *Robust contactless heart-rate estimation from 24 GHz continuous-wave radar during postural and respiratory maneuvers using a compact multi-channel convolutional network with label-distribution learning*, submitted to Biomedical Signal Processing and Control.

The pipeline converts the raw I/Q radar signals of the public clinical dataset of Schellenberger et al. (2020) into 10 s windows with a quality-controlled ECG reference, evaluates four classical estimators, and trains a 0.39 M-parameter 1D residual CNN (RadarHRNet) that predicts a distribution over heart rate. All results use 10-fold subject-wise cross-validation.

| Method (all scenarios, 42,011 windows) | MAE (bpm) | within ±5 bpm |
|---|---|---|
| Pulse-band FFT | 5.90 | 75.5% |
| Pulse-band ACF | 5.29 | 77.6% |
| Heart-sound-envelope ACF | 7.05 | 75.9% |
| Median of 3 (fusion) | 4.70 | 79.9% |
| **RadarHRNet (proposed)** | **0.78** | **97.8%** |

## Data

The dataset is **not** included. Download it (CC BY 4.0) from figshare:
https://doi.org/10.6084/m9.figshare.12186516

S. Schellenberger et al., *A dataset of clinically recorded radar vital signs with synchronised reference sensor signals*, Sci. Data 7 (2020) 291. https://doi.org/10.1038/s41597-020-00629-5

Download the three archives `datasets_subject_01_to_10_scidata.zip`, `datasets_subject_11_to_20_scidata.zip` and `datasets_subject_21_to_30_scidata.zip` and extract them into `data/extracted/`, so that the `.mat` files are found under it (for example `data/extracted/GDN0001/GDN0001_1_Resting.mat`). The scripts search recursively, so the exact folder depth does not matter. About 6 GB of disk space is needed for the archives and about the same again for the extracted files.

## Installation

Python 3.10 or newer. Install PyTorch for your platform first (see https://pytorch.org), then:

```
pip install -r requirements.txt
```

The results in the paper were obtained with Python 3.14, PyTorch 2.15 (CUDA), NumPy 2.5, SciPy 1.18, pandas 3.1 and matplotlib 3.11 on an Intel Core i7-12650H with an NVIDIA GeForce RTX 3060 Laptop GPU. Training runs on CPU as well, but is much slower.

## Reproducing the results

Run all commands from the `src` folder.

```
cd src
python test_dsp_synthetic.py                 # sanity check of I/Q correction and demodulation on synthetic data
python build_windows.py ../data/extracted    # preprocessing -> data/windows/*.npz (classical estimates included)
python train.py --tag cnn_all                # proposed model, 10-fold subject-wise CV (~15 min on a laptop GPU)
python evaluate.py cnn_all                   # Table 1 metrics, Wilcoxon tests, quick-look figures
python train.py --tag ctrl_shuffled --shuffle-labels --max-folds 3   # label-shuffling control
python train.py --channels 2   --tag abl_disp                        # channel ablations (Table 3)
python train.py --channels 0   --tag abl_pulse
python train.py --channels 1   --tag abl_hs
python train.py --channels 0,1 --tag abl_pulse_hs
python analysis_extra.py                     # time-shift test, confidence/coverage, TiltUp statistics, ablation tests,
                                             # per-subject error vs sex, age and BMI (needs data/raw/additional_data.xlsx)
python make_tables.py                        # Tables 1-3 (incl. respiration) -> results/tables.json
python stats_cost.py                         # dataset statistics, parameters, MACs, CPU latency
python fig_paper.py cnn_all                  # journal figures -> results/figures/Figure_1..4 (.pdf, 600 dpi .png)
python fig_graphical_abstract.py cnn_all     # graphical abstract -> results/figures/Graphical_abstract.*
```

`run_all.sh` (Linux/macOS) and `run_all.ps1` (Windows) run the whole sequence. Training saves one checkpoint file per fold in `results/folds_<tag>/` and resumes from it when restarted.

The `results/` folder already contains the out-of-fold predictions used in the paper (`pred_<tag>.npz`, with the run arguments in `pred_<tag>.json`), so `evaluate.py`, `analysis_extra.py` and `make_tables.py` (Tables 1 and 3) can be run without retraining; Table 2 and the TiltUp statistics also need the preprocessed windows. Each `pred_<tag>.npz` contains, per window: reference HR `y`, network prediction `pred`, confidence `conf`, test fold `fold`, `subject`, `scenario`, window centre time `t_center` and the classical estimates `hr_fft`, `hr_acf`, `hr_hs`.

Helper scripts for inspection: `inspect_data.py <extracted-root>` (file structure), `baseline_one.py <file.mat>` (classical estimators on one recording), `check_ecg.py <file.mat>` (per-lead ECG diagnostics), `plot_windows.py <recording-name>` (HR series of one processed recording).

## Method summary

* I/Q imbalance correction by direct least-squares ellipse fitting, arctangent demodulation, displacement = λφ/(4π), λ = 12.49 mm.
* Three channels at 100 Hz: pulse band (0.75–3 Hz), heart-sound envelope (16–80 Hz, |Hilbert|, 0.5–8 Hz), broadband displacement (0.5–20 Hz); 10 s windows, 2 s step, z-scored.
* ECG reference: R-peak detection per lead, per-window selection of the cleaner lead (IBI 0.33–2 s, CV ≤ 0.2), window rejected if leads disagree by > 5 bpm.
* RadarHRNet: 1D ResNet (5 strided residual blocks, 32–128 filters), mean + max pooling, 141 outputs (40–180 bpm). Gaussian soft labels (σ = 2 bpm), cross-entropy, label-consistent time-stretch augmentation (factor 0.85–1.15, HR scaled accordingly). Prediction = probability-weighted mean within ±5 bpm of the mode; confidence = probability mass in that interval.
* AdamW, one-cycle learning rate (max 3e-3), batch 256, 30 epochs, mixed precision.

## License

Code: MIT License (see `LICENSE`). The dataset is distributed by its authors under CC BY 4.0 and must be cited as above.

## Citation

If you use this code, please cite the paper (citation will be updated after publication), the dataset publication, and this software:

S. Abdukarimov, *radar-hr-cnn: Contactless heart-rate estimation from 24 GHz CW radar with a compact CNN*, Zenodo, 2026. https://doi.org/10.5281/zenodo.24665251 (this DOI always resolves to the latest version; the version used in the paper is v1.1.0)
