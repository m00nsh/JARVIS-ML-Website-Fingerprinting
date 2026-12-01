#!/usr/bin/env bash
set -e
python -m src.train_cnn --arch varcnn --input dir  --seed 0  --ow
python -m src.train_cnn --arch varcnn --input dir  --seed 1  --ow
python -m src.train_cnn --arch varcnn --input time --seed 1  --ow
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42 --ow
python -m src.openworld_eval
python -m src.ow_logits
python -m src.ow_score_eval
python -m src.ow_bg_eval
python -m src.ow_binary
