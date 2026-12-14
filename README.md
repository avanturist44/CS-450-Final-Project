# Does report alignment make ECG models more robust to noise?

CS 450 final project, Fall 2026.

We train the same 1D CNN on PTB-XL in two ways and compare how each performs when noise is added to the test ECGs:

- **baseline**: ECG only, trained with a classification loss
- **aligned**: the same network, trained with the classification loss plus a contrastive loss that pulls each ECG toward the embedding of its own report

Reports are used during training only. At test time both models predict from the ECG alone.

For a given seed the two models start from the same encoder weights and see the same batches in the same order, so the extra loss term is the only difference between them. The aligned model's loss is the classification loss plus `contrastive_weight` times a symmetric contrastive loss with a fixed temperature (both set in the config).

## What the final report covers

The report evaluates the baseline only: the ECG-only CNN on the clean test fold and under 24 noise conditions. To reproduce those numbers:

```
python -m src.prepare
for s in 0 1 2; do python -m src.train --model baseline --seed $s; done
python -m src.eval --models baseline
```

The report's tables use seed 0. The aligned model is implemented (`--model aligned`) but was not trained or evaluated for the report. Comparing the two under the same noise conditions is the next step.

## Layout

```
configs/default.yaml      all settings
scripts/download_data.sh  fetches PTB-XL and the noise records
src/prepare.py            one-time preprocessing into data/cache
src/data.py               labels, folds, signals, dataset
src/noise.py              adds recorded noise at a chosen SNR
src/text.py               report cleaning and text embeddings
src/models.py             CNN encoder, classifier, projection layers
src/losses.py             contrastive loss
src/metrics.py            thresholds, macro-F1, AUROC, per-class recall
src/train.py
src/eval.py
```

## Setup

Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

```
bash scripts/download_data.sh
```

This downloads PTB-XL 1.0.3 (a 1.7 GB zip) and the three noise records (baseline wander, muscle artifact, electrode motion) from the MIT-BIH Noise Stress Test Database into `data/`.

If you already have PTB-XL, copy or symlink it to `data/ptb-xl` first and the script will only fetch the noise records.

## Running

```
python -m src.prepare
python -m src.train --model baseline --seed 0
python -m src.train --model aligned --seed 0
python -m src.eval
```

`prepare` only has to run once. It skips anything already in `data/cache`; pass `--force` to rebuild. `train` keeps the epoch with the best validation AUROC, picks one decision threshold per class on the validation fold, and saves both to `outputs/checkpoints/`, with a per-epoch log in `outputs/logs/`. `eval` scores every checkpoint it finds on the clean test fold and on each noise condition, and writes `outputs/results.csv`.

Every command reads `configs/default.yaml` unless you pass `--config`.

## Reports

The reports are mostly German, with some English and a little Swedish, so they are embedded as they are with a frozen multilingual sentence encoder (`paraphrase-multilingual-MiniLM-L12-v2`) and never translated. The encoder runs once in `prepare` and its output is cached.

Before embedding, each report is lowercased and stripped of the ECG machine's sign-off line and of annotator edit notes. Reports with no content ("trace only requested" or empty) are treated as missing, and those ECGs are left out of the contrastive loss. Many ECGs share the exact same report text, so each distinct text gets an id that the loss uses to avoid treating identical reports as mismatches.

Only training-fold reports are ever read during training.

## Noise

Noise is added to the test ECGs only, in mV, before normalization. Each lead gets its own random 10 second piece of a noise record, scaled so that the lead's signal-to-noise ratio hits the target. SNR here is plain power over the 10 second window with the mean removed, at 100 Hz. It is not the QRS-based definition used by PhysioNet's `nst` tool, so the dB values are not directly comparable with that.

The noise records are resampled from 360 to 100 Hz with an anti-aliasing filter. The muscle record is also high-passed at 1 Hz, because most of its power is slow drift and it would otherwise repeat the baseline wander condition. The `all` condition mixes the three types at equal power.

The same seed is used at every noise level, so both models see identical noisy ECGs and only the noise strength changes between levels.

## Splits

We use the folds that ship with PTB-XL: 1-8 for training, 9 for validation, 10 for testing. Patients never appear in more than one fold.
