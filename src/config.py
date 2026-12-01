import os
from pathlib import Path

# ===================== Colab / Google Drive 설정 =====================
# 먼저 드라이브를 마운트한 뒤
#     from google.colab import drive; drive.mount('/content/drive')
# 아래 [빈칸 1]을 채우면 됩니다. 예:
#     GDRIVE_ROOT = '/content/drive/MyDrive/wf_project'
# 이 폴더 안에 mon_standard.pkl, unmon_standard10.pkl 이 있어야 하고,
# 모든 산출물(ckpt/cache/probs/history, *.npz, figures)은
# GDRIVE_ROOT/wf_pipeline 아래에 저장됩니다.
GDRIVE_ROOT = ''  # <<< [빈칸 1] 구글 드라이브 경로

# Extra credit(.cell 분할 데이터)을 돌릴 때만 채우면 됩니다.
# mon/ts, unmon/ts 폴더를 담고 있는 상위 폴더(…/path5) 경로. 예:
#     GDRIVE_CELLS = '/content/drive/MyDrive/wf_project/path5'
GDRIVE_CELLS = ''         # <<< [빈칸 2] (선택) path5 폴더 경로
# =====================================================================

if not GDRIVE_ROOT and 'WF_PROJECT_ROOT' not in os.environ:
    raise RuntimeError(
        'src/config.py 의 GDRIVE_ROOT 를 채우거나 WF_PROJECT_ROOT '
        '환경변수를 설정하세요.')

PROJECT_ROOT = Path(os.environ.get('WF_PROJECT_ROOT', GDRIVE_ROOT))
MON_PKL = PROJECT_ROOT / 'mon_standard.pkl'
UNMON_PKL = PROJECT_ROOT / 'unmon_standard10.pkl'
CELLS_ROOT = Path(os.environ.get('WF_CELLS_ROOT',
                                 GDRIVE_CELLS or PROJECT_ROOT / 'path5'))

WORK_DIR = Path(os.environ.get('WF_WORK_DIR', PROJECT_ROOT / 'wf_pipeline'))
CKPT_DIR = WORK_DIR / 'ckpt'      # trained model weights
PROBS_DIR = WORK_DIR / 'probs'    # per-model softmax outputs
CACHE_DIR = WORK_DIR / 'cache'    # extracted feature matrices
HIST_DIR = WORK_DIR / 'history'   # per-epoch validation accuracy

for _d in (CKPT_DIR, PROBS_DIR, CACHE_DIR, HIST_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42            # split seed, fixed across every experiment
N_CLASSES = 95       # monitored websites
N_SITES = 95
URL_PER_SITE = 10
TOTAL_URLS = 950

N_JOBS = min(8, os.cpu_count() or 4)       # sklearn / 특징 추출
POOL_WORKERS = min(8, os.cpu_count() or 2) # .cell 파싱 멀티프로세스
NUM_WORKERS = 2                            # DataLoader workers
