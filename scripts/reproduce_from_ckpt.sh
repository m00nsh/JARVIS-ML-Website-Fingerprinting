#!/usr/bin/env bash
# Evaluation only: reproduces every headline number from the released checkpoints.
set -e
python -m src.refit_eval        # closed-world 98.24%
python -m src.openworld_eval    # open-world MSP, AUROC 98.60%
python -m src.ow_logits
python -m src.ow_score_eval     # zneg, AUROC 98.91%
python -m src.ow_bg_eval        # background class + hybrid, TPR 100% / FPR 0.02% / 98.58%
python -m src.ts_real --mode baseline   # extra: 2.30%
python -m src.ts_real --mode select     # extra: 28.79%
python -m src.ts_ow
python -m src.ts_ow_bg          # extra open world: AUROC 83.58%, hybrid 20.61%
