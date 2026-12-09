"""Run the cached pilot pipeline without overwriting rating workbooks or fetching data."""
import subprocess
import sys
from pathlib import Path

scripts = Path(__file__).resolve().parent
for name in ("prepare_documents.py", "analyze_pilot.py"):
    subprocess.run([sys.executable, str(scripts / name)], check=True)
