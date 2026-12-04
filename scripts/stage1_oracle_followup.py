"""Continue remaining inverse methods after the current long CUDA trajectory finishes."""
import json
import subprocess
import sys
import time
from pathlib import Path

from gpu_lease import identity

ROOT = Path(__file__).resolve().parents[1]
pid = int(sys.argv[1])
birth = identity(pid)
while birth is not None and identity(pid) == birth:
    time.sleep(10)
python = str(ROOT / '.venv/bin/python')
subprocess.run([python, '-u', 'scripts/stage1_oracle_gpu.py'], cwd=ROOT, check=True)
subprocess.run([python, '-u', 'scripts/score_oracle_trajectories.py'], cwd=ROOT, check=True)
