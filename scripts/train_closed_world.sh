#!/usr/bin/env bash
set -e
python -m src.analyze --mode eda
python -m src.extract_features
python -m src.analyze --mode importance
python -m src.train_classical --mode compare
python -m src.train_classical --mode stack
# E0 members
python -m src.train_cnn --arch varcnn --input dir  --seed 0
python -m src.train_cnn --arch varcnn --input dir  --seed 1
python -m src.train_cnn --arch varcnn --input time --seed 1
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42
# E6 refit (epoch budgets = best validated epochs; confirm against history/*.json)
python -m src.train_cnn --arch varcnn --input dir  --seed 0  --refit --epochs 35
python -m src.train_cnn --arch varcnn --input dir  --seed 1  --refit --epochs 46
python -m src.train_cnn --arch varcnn --input time --seed 1  --refit --epochs 50
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42 --refit
python -m src.refit_eval
