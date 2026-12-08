"""Put the repository's src/ on sys.path before `emnlp_audit` is imported.

`uv sync` installs the package in editable mode via a .pth file. Python >= 3.13 on macOS skips
.pth files that carry the "hidden" file flag (which some setups add), so `import emnlp_audit`
can fail inside `uv run`. Every script imports this module first, which makes the scripts work
either way.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
