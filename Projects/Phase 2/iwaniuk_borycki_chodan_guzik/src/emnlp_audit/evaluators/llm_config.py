"""Loading of the versioned LLM settings in config/llm.toml.

Resolution order (later wins): [generation] / [routing] defaults -> [models."<model id>"] settings
for the selected model -> CLI overrides. The resolved values (`generation`, `routing`,
`model_checkpoint`) are what a run sends and records in its config.json.
"""

import copy
import tomllib
from pathlib import Path

from emnlp_audit import paths
from emnlp_audit.provenance import sha256_file

SECTION_OF = {
    "temperature": "generation", "seed": "generation", "max_output_tokens": "generation",
    "reasoning_effort": "generation", "response_format": "generation",
    "max_paper_chars": "input", "anonymize": "input", "concurrency": "request",
}
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def load_llm_config(path: Path | None = None, **overrides) -> dict:
    """Return the resolved config dict. `overrides` with value None are ignored.

    Recognised overrides: model, prompt_file, rubric_version, temperature, seed, max_output_tokens,
    reasoning_effort, max_paper_chars, anonymize, concurrency, response_format.
    """
    path = Path(path) if path else paths.LLM_CONFIG_PATH
    cfg = copy.deepcopy(tomllib.loads(path.read_text(encoding="utf-8")))
    cfg["config_path"] = paths.to_repo_relative(path) if path.resolve().is_relative_to(paths.REPO_ROOT) else str(path)
    cfg["config_sha256"] = sha256_file(path)
    model = overrides.get("model") or cfg.get("default_model")
    cfg["model"] = model

    per_model = copy.deepcopy(cfg.get("models", {}).get(model, {}))
    cfg["model_checkpoint"] = per_model.pop("checkpoint", "")
    routing = per_model.pop("routing", None)
    cfg["routing"] = copy.deepcopy(routing) if routing is not None else copy.deepcopy(cfg.get("routing", {}))
    for key, value in per_model.items():  # e.g. reasoning_effort, max_output_tokens
        cfg.setdefault(SECTION_OF.get(key, "generation"), {})[key] = value

    for key, value in overrides.items():
        if value is None or key == "model":
            continue
        if key in SECTION_OF:
            cfg.setdefault(SECTION_OF[key], {})[key] = value
        else:
            cfg[key] = value
    effort = cfg.get("generation", {}).get("reasoning_effort", "none")
    if effort not in REASONING_EFFORTS:
        raise SystemExit(f"Unknown reasoning_effort {effort!r}; use one of {REASONING_EFFORTS}")
    return cfg


def price_for(cfg: dict, model: str) -> dict | None:
    return cfg.get("pricing", {}).get(model)


def all_models(cfg: dict) -> list[str]:
    return [cfg["default_model"], *cfg.get("secondary_models", [])]
