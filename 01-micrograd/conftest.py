import sys
from pathlib import Path

# 让测试能 `from engine import Value`
sys.path.insert(0, str(Path(__file__).parent))
