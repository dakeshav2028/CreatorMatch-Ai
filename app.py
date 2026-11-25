"""
CreatorMatch AI - Root Entrypoint
Invokes src.app.run_app() explicitly on every Streamlit script execution.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

for p in [str(ROOT_DIR), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.app import run_app

if __name__ == "__main__" or "streamlit" in sys.modules:
    run_app()
