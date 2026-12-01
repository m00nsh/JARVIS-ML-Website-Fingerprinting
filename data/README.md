# Data

The datasets are not part of this repository. Both were provided by the course TAs.

## Main project
- `mon_standard.pkl` (19,000 monitored traces)
- `unmon_standard10.pkl` (10,000 unmonitored traces)

Download them from the course shared drive and put both in one folder, e.g.
`/content/drive/MyDrive/wf_project`. Point the code to it with
`WF_PROJECT_ROOT` (or `GDRIVE_ROOT` in `src/config.py`).

## Extra credit (TrafficSliver 5-path split traffic)
Download `mon.zip` and `unmon.zip` from the
[TA-provided Google Drive folder](https://drive.google.com/drive/folders/1eLe4olc2sjcBnyaOKdMfKzAi7-RQhLoW).
Only these two files were used (not the `mon_25/50/75` or `unmon_5000/10000/15000` variants).

Unzip them so that the folder layout is:

```
<WF_CELLS_ROOT>/                 default: <WF_PROJECT_ROOT>/path5
├── mon/ts/{site}-{instance}_split_{k}.cell   (+ {site}-{instance}_join.cell)
└── unmon/ts/{id}_split_{k}.cell
```

Then build the cache once:

```bash
python -m src.cells_data         # → cache/mon_cells.pkl, cache/unmon_cells.pkl
python -m src.cells_data join    # → cache/join_cells.pkl
```
