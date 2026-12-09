"""Robustness curves from a PoC result file: one figure per perturbation scale.

  python figures.py ../results/poc/poc_openai_n600.json
  -> <result>_curves_small.{pdf,png} (1-5% edges removed)
     <result>_curves_large.{pdf,png} (5/10/15/20/25% edges removed)
Older result files without fracs_small / fracs_large give a single <result>_curves figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import load_json  # noqa: E402


def series(d, key, mode, pcts, seeds):
    xs, ms, sds = [0], [], []
    clean = d[key]["graph_clean"]
    ms.append(clean); sds.append(0.0)
    for p in pcts:
        vals = [d[key][f"graph_{mode}{p}_s{s}"] for s in seeds]
        xs.append(p); ms.append(np.mean(vals)); sds.append(np.std(vals))
    return xs, ms, sds


def plot(r, path, pcts, suffix, title):
    seeds = r["config"].get("perturb_seeds", (0, 1, 2))
    ret = {k: 100 * v["all_gold@5"] for k, v in r["retrieval"].items()}
    panels = [("all_gold@5 (%)", {"ret": ret})]
    if r["generation"]:
        panels.append(("answer F1", {"ret": {k: v["F1"] for k, v in r["generation"].items()}}))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.7))
    axes = np.atleast_1d(axes)
    for ax, (label, d) in zip(axes, panels):
        for mode, c in (("random", "#4C72B0"), ("targeted", "#C44E52")):
            xs, ms, sds = series(d, "ret", mode, pcts, seeds)
            ax.errorbar(xs, ms, yerr=sds, marker="o", capsize=3, color=c, label=f"graph, {mode}")
        ax.axhline(d["ret"]["dense_rerank"], ls="--", color="gray", label="dense + rerank")
        ax.axhline(d["ret"]["bm25"], ls=":", color="black", label="BM25")
        ax.set_xlabel("edges removed (%)"); ax.set_ylabel(label); ax.set_xticks([0, *pcts])
    axes[0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out = f"{Path(path).with_suffix('')}_curves{suffix}"
    fig.savefig(f"{out}.pdf"); fig.savefig(f"{out}.png", dpi=150)
    print("saved", f"{out}.pdf")


def pct(fracs):
    return [round(100 * f) for f in fracs]


def main(path):
    r = load_json(Path(path))
    cfg = r["config"]
    if "fracs_small" in cfg:
        plot(r, path, pct(cfg["fracs_small"]), "_small", "small scale: 1-5% of edges removed")
        plot(r, path, pct(cfg["fracs_large"]), "_large", "large scale: 5-25% of edges removed")
    else:
        plot(r, path, pct(cfg["fracs"]), "", None)


if __name__ == "__main__":
    main(sys.argv[1])
