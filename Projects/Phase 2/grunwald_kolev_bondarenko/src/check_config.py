"""Check that configs/poc.yaml matches the constants and defaults in the code.

Reads the source files with `ast`, so it needs neither torch nor an API key:
  python src/check_config.py   ->  "configs/poc.yaml matches the code (N checks)" or a list of mismatches
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def load_yaml(path: Path) -> dict:
    """Tiny YAML reader for this file's subset (nested maps, flow lists/maps, scalars, comments)."""
    root: dict = {}
    stack = [(-1, root)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        val = val.strip()
        if val == "":
            parent[key] = {}
            stack.append((indent, parent[key]))
        else:
            parent[key] = parse_scalar(val)
    return root


def parse_scalar(v: str):
    if v.startswith("[") and v.endswith("]"):
        return [parse_scalar(x.strip()) for x in split_top(v[1:-1])] if v[1:-1].strip() else []
    if v.startswith("{") and v.endswith("}"):
        return {k.strip(): parse_scalar(x.strip()) for k, _, x in (p.partition(":") for p in split_top(v[1:-1]))}
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch in "[{"
        depth -= ch in "]}"
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur] if cur.strip() else out


def constants(path: Path) -> dict:
    """Module-level NAME = literal assignments."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def defaults(path: Path, func: str, need: str | None = None) -> dict:
    """Keyword defaults of a function or method, by name (the first one that has `need`, if given)."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            args = node.args.args[-len(node.args.defaults):] if node.args.defaults else []
            found = {a.arg: ast.literal_eval(d) for a, d in zip(args, node.args.defaults)}
            if need is None or need in found:
                return found
    raise KeyError(f"{func}({need})")


def main() -> int:
    cfg = load_yaml(ROOT / "configs" / "poc.yaml")
    poc, gen, ret, gr = (constants(SRC / f) for f in ("poc.py", "generate.py", "retrievers.py", "graph.py"))
    search = defaults(SRC / "graph.py", "search", "damping")
    tune_src = (SRC / "tune.py").read_text(encoding="utf-8")
    boot = defaults(SRC / "stats.py", "paired_bootstrap")
    g, rd, p = cfg["retrieval"]["graph"], cfg["reader"], cfg["perturbation"]
    checks = [
        ("perturbation.seeds", p["seeds"], list(poc["SEEDS"])),
        ("perturbation.fracs_small", p["fracs_small"], list(poc["FRACS_SMALL"])),
        ("perturbation.fracs_large", p["fracs_large"], list(poc["FRACS_LARGE"])),
        ("retrieval.k_reader", cfg["retrieval"]["k_reader"], poc.get("K")),
        ("retrieval.dense_model", cfg["retrieval"]["dense_model"], ret["EMB_MODEL"]),
        ("retrieval.rerank_model", cfg["retrieval"]["rerank_model"], ret["RERANK_MODEL"]),
        ("retrieval.dense_top_k_for_rerank", cfg["retrieval"]["dense_top_k_for_rerank"], defaults(SRC / "retrievers.py", "search", "k_dense")["k_dense"]),
        ("graph.skip_entity_labels", sorted(g["skip_entity_labels"]), sorted(gr["SKIP_LABELS"])),
        ("graph.ner_model", g["ner_model"].split()[0], defaults(SRC / "graph.py", "__init__")["nlp_model"]),
        ("graph.damping", g["damping"], search["damping"]),
        ("graph.passage_weight", g["passage_weight"], search["passage_weight"]),
        ("graph.specificity", g["specificity"], search["specificity"]),
        ("graph.dense_seed_top_k", g["dense_seed_top_k"], search["k_dense"]),
        ("graph.ppr_iterations", g["ppr_iterations"], search["iters"]),
        ("reader.model", rd["model"], gen["DEFAULT_MODEL"]),
        ("reader.prices", {k: list(v) for k, v in rd["prices_usd_per_1M_tokens"].items()},
         {k: list(v) for k, v in gen["PRICES"].items()}),
        ("reader.temperature/max/seed in generate.py", True,
         all(s in (SRC / "generate.py").read_text(encoding="utf-8") for s in
             ("temperature=0", f"max_completion_tokens={rd['max_output_tokens']}", f"seed={rd['seed']}", 'reasoning_effort="none"'))),
        ("tuning grid in tune.py", True,
         f"itertools.product({tuple(cfg['tuning']['damping'])}, {tuple(cfg['tuning']['passage_weight'])}, (False, True))" in tune_src),
        ("tuning seed / n", True, f"n_tune={cfg['data']['tuning_split']['n']}, tune_seed={cfg['data']['tuning_split']['seed']}" in tune_src),
        ("evaluation.bootstrap_resamples", cfg["evaluation"]["bootstrap_resamples"], boot["n_boot"]),
        ("evaluation.bootstrap_seed", cfg["evaluation"]["bootstrap_seed"], boot["seed"]),
        ("data.poc_sample.n / seed (poc.py defaults)", True,
         all(s in (SRC / "poc.py").read_text(encoding="utf-8") for s in
             (f'"--n", type=int, default={cfg["data"]["poc_sample"]["n"]}', f'"--seed", type=int, default={cfg["data"]["poc_sample"]["seed"]}'))),
    ]
    bad = [(name, want, got) for name, want, got in checks if want != got]
    for name, want, got in bad:
        print(f"MISMATCH {name}: config {want!r} vs code {got!r}")
    if not bad:
        print(f"configs/poc.yaml matches the code ({len(checks)} checks)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
