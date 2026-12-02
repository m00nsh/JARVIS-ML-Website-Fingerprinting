#!/usr/bin/env bash
set -e
python -m src.analyze --mode eda
python -m src.extract_features
python -m src.analyze --mode importance
python -m src.train_classical --mode compare
python -m src.train_classical --mode stack
# 11 CNN candidates (E0 = varcnn dir s0, dir s1, time s1, df tik s42)
for k in dir tik both; do python -m src.train_cnn --arch df --input $k --len 5000 --seed 42; done
for k in dir both; do for s in 0 1; do python -m src.train_cnn --arch df --input $k --len 10000 --augment --seed $s; done; done
for k in dir time; do for s in 0 1; do python -m src.train_cnn --arch varcnn --input $k --seed $s; done; done
python -m src.ensemble
# E6 refit (epoch budgets 35/46/50/50 = best validated epochs; logged 0-indexed as 33/45/49/50)
python -m src.train_cnn --arch varcnn --input dir  --seed 0  --refit --epochs 35
python -m src.train_cnn --arch varcnn --input dir  --seed 1  --refit --epochs 46
python -m src.train_cnn --arch varcnn --input time --seed 1  --refit --epochs 50
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42 --refit
python -m src.refit_eval
