#!/usr/bin/env bash
set -e
python -m src.cells_data
python -m src.cells_data join
python -m src.ts_real --mode baseline
for s in 0 1;   do python -m src.ts_real --mode train --arch varcnn --input dir  --seed $s --sim 0.5; done
for s in 0 1 2; do python -m src.ts_real --mode train --arch varcnn --input time --seed $s --sim 0.5; done
python -m src.ts_real --mode train --arch df --input tik  --seed 42
python -m src.ts_real --mode train --arch df --input tik  --seed 0
python -m src.ts_real --mode train --arch df --input both --seed 42
python -m src.ts_real --mode select
# open world on split traffic (background class)
python -m src.ts_real --mode train --arch varcnn --input time --seed 1  --ow
python -m src.ts_real --mode train --arch df     --input tik  --seed 42 --ow
python -m src.ts_real --mode train --arch df     --input tik  --seed 0  --ow
python -m src.ts_real --mode train --arch df     --input both --seed 42 --ow
python -m src.ts_ow
python -m src.ts_ow_bg
