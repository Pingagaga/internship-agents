import sys
from pathlib import Path

# 讓 `pytest module_e_check/tests` 從 repo 根目錄找得到 common、stubs
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
