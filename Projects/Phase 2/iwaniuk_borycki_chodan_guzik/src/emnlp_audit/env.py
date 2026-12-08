"""Minimal `.env` loader (no third-party dependency) and API-key access.

Only `KEY=VALUE` lines are understood; blank lines and lines starting with `#` are ignored, an
optional `export ` prefix is accepted, and matching single or double quotes around the value are
stripped. Variables that are already set in the environment are never overwritten, so an exported
shell variable takes precedence over the file. Values are never printed or logged.
"""

import os
from pathlib import Path

from emnlp_audit import paths

OPENROUTER_KEY_VAR = "OPENROUTER_API_KEY"


def parse_env_file(text: str) -> dict[str, str]:
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:  # inline comment after an unquoted value
            value = value.split(" #", 1)[0].strip()
        if key:
            out[key] = value
    return out


def load_dotenv(path: Path | None = None) -> list[str]:
    """Load variables from `path` (default: repo-root .env). Returns the names that were set."""
    path = Path(path) if path else paths.ENV_PATH
    if not path.exists():
        return []
    loaded = []
    for key, value in parse_env_file(path.read_text(encoding="utf-8")).items():
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


class MissingApiKeyError(SystemExit):
    pass


def require_openrouter_key() -> str:
    """Return the OpenRouter key from the environment (after loading .env) or exit with a clear message."""
    load_dotenv()
    key = os.environ.get(OPENROUTER_KEY_VAR, "").strip()
    if not key:
        raise MissingApiKeyError(
            f"ERROR: {OPENROUTER_KEY_VAR} is not set.\n"
            f"  1. cp .env.example .env\n"
            f"  2. put your key after '{OPENROUTER_KEY_VAR}=' in {paths.ENV_PATH} (the file is gitignored)\n"
            f"  or export {OPENROUTER_KEY_VAR} in your shell.\n"
            "  To check prompt construction and the cost estimate without a key, add --dry-run."
        )
    return key
