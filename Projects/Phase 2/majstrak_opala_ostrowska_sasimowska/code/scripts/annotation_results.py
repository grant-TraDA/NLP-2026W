"""Results of the annotation: cleaning, agreement and clickbait rate per period.

Tables go to reports/annotation/, aggregated labels to data/labels/labels_per_headline.csv.

Usage: python scripts/annotation_results.py FOLDER --key klucz.csv [--team TEAM_FOLDER]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.annotation.agreement import fleiss_kappa, krippendorff_alpha, read_one, to_binary, to_label
from src.ocr.confidence import text_confidence
from src.periods import ROOT

PERIOD_NAMES = {"interwar": "1918-39", "occupation": "1939-45", "prl": "1945-89", "post1989": "1989-now"}
FILE = re.compile(r"paczka_0*(\d+)", re.IGNORECASE)
N_BOOT = 2000
CUES = {"question mark": r"\?", "ellipsis": r"\.\.\.|…", "exclamation mark": r"!"}
PUBLIC = {"interwar", "occupation"}  # headline text may be released only for 1918-45
OUT = ROOT / "reports/annotation"
COUNTS = ROOT / "data/labels/labels_per_headline.csv"


def load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long table of labels, one row per file with what happened to it)."""
    files, kept, seen = [], [], {}
    for path in sorted(folder.iterdir()):
        m = FILE.match(path.name)
        if not m or path.suffix.lower() not in {".xlsx", ".docx", ".txt"}:
            continue
        batch = int(m.group(1))
        try:
            df, consent = read_one(path)
        except Exception as e:
            files.append({"file": path.name, "batch": batch, "status": f"unreadable: {e}"})
            continue
        df = df.rename(columns={"id": "item_id", "naglowek": "headline"})
        df["clickbait"] = df["clickbait"].map(to_label)
        df["nieczytelne"] = df.get("nieczytelne", pd.Series(index=df.index)).map(to_binary)
        filled = int(df["clickbait"].notna().sum())
        signature = (batch, tuple(df.sort_values("item_id")["clickbait"].fillna(-1)))
        if signature in seen:
            status = f"duplicate of {seen[signature]}"
        elif filled < len(df) / 2:
            status = "less than half filled"
        else:
            status = "kept"
            seen[signature] = path.name
            df["batch"] = batch
            df["english"] = "_en" in path.stem.lower()
            df["consent"] = consent
            kept.append(df[["batch", "item_id", "clickbait", "nieczytelne", "english", "consent"]])
        files.append({"file": path.name, "batch": batch, "status": status, "filled": filled})
    long = pd.concat(kept, keys=range(len(kept)), names=["file_no"]).reset_index(level=0)
    # anonymous ids: batch number and a running letter, no part of the file name
    order = long.groupby("file_no")["batch"].first().sort_values(kind="stable")
    ids = {f: f"b{b:03d}{chr(97 + i)}" for b, g in order.groupby(order) for i, f in enumerate(g.index)}
    long["annotator"] = long.pop("file_no").map(ids)
    return long.reset_index(drop=True), pd.DataFrame(files)


def load_team(folder: Path, team_key: pd.DataFrame) -> pd.DataFrame:
    """Labels of the team batch: every member labels the same headlines (ids t001...).

    Members get anonymous ids (m1, m2, ...) in file-name order.
    """
    rows = []
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".xlsx", ".docx", ".txt"})
    for i, path in enumerate(paths, 1):
        df, _ = read_one(path)
        df = df.rename(columns={"id": "item_id"})
        df["clickbait"] = df["clickbait"].map(to_label)
        df["nieczytelne"] = df.get("nieczytelne", pd.Series(index=df.index)).map(to_binary)
        rows.append(df[["item_id", "clickbait", "nieczytelne"]].assign(annotator=f"m{i}"))
    long = pd.concat(rows, ignore_index=True)
    return long.merge(team_key[["item_id", "period", "control", "class_tak_share", "extraction"]], on="item_id")


def agreement(df: pd.DataFrame) -> tuple[float, float, int]:
    """alpha, Fleiss kappa, items with at least 2 labels (unreadable labels skipped)."""
    ok = df[(df["nieczytelne"] == 0) & df["clickbait"].notna()]
    units = ok.groupby("item_id")["clickbait"].apply(list).to_dict()
    units = {k: v for k, v in units.items() if len(v) >= 2}
    return krippendorff_alpha(units), fleiss_kappa(units), len(units)


def item_table(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[(df["nieczytelne"] == 0) & df["clickbait"].notna()]
    t = ok.groupby("item_id")["clickbait"].agg(n="size", tak="sum").reset_index()
    t["share"] = t["tak"] / t["n"]
    t["majority"] = (t["share"] > 0.5).astype(float)
    t.loc[t["share"] == 0.5, "majority"] = 0.5  # a tie counts half
    return t


def boot_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def diff_ci(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    diffs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
             for _ in range(N_BOOT)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return a.mean() - b.mean(), lo, hi


def agreement_row(round_: str, name: str, df: pd.DataFrame) -> dict:
    a, k, n = agreement(df)
    return {"round": round_, "set": name, "headlines": n, "alpha": a, "kappa": k,
            "unreadable": df["nieczytelne"].mean()}


def rate_row(round_: str, period: str, df: pd.DataFrame, rng, source: str = "all") -> tuple[dict, np.ndarray]:
    """Share of TAK labels and of headlines with a TAK majority, with bootstrap CIs."""
    t = item_table(df)
    t = t[t["n"] >= 2]
    share, maj = t["share"].to_numpy(), t["majority"].to_numpy()
    lo, hi = boot_ci(share, rng)
    mlo, mhi = boot_ci(maj, rng)
    return {"round": round_, "period": PERIOD_NAMES.get(period, period), "source": source,
            "headlines": len(t), "tak_share": share.mean(), "tak_lo": lo, "tak_hi": hi,
            "majority": maj.mean(), "majority_lo": mlo, "majority_hi": mhi}, maj


def diff_row(name_a: str, name_b: str, a: np.ndarray, b: np.ndarray, rng) -> dict:
    d, lo, hi = diff_ci(a, b, rng)
    return {"a": name_a, "b": name_b, "diff": d, "lo": lo, "hi": hi}


def three_labels(long: pd.DataFrame, rng, runs: int = 200) -> pd.DataFrame:
    """The design gave every headline 3 labels; several students took the same batch,
    so most headlines got 7-9. Does the result change if we keep 3 random labels?"""
    ok = long[(long["nieczytelne"] == 0) & long["clickbait"].notna()]
    ok = ok[ok.groupby("item_id")["item_id"].transform("size") >= 3]
    res = []
    for _ in range(runs):
        s = ok.assign(r=rng.random(len(ok))).sort_values("r").groupby("item_id").head(3)
        units = s.groupby("item_id")["clickbait"].apply(list).to_dict()
        maj = s.groupby("item_id").agg(p=("period", "first"), m=("clickbait", "mean"))
        rates = (maj["m"] > 0.5).groupby(maj["p"]).mean()
        res.append({"alpha": krippendorff_alpha(units), "kappa": fleiss_kappa(units),
                    **{f"majority {PERIOD_NAMES[p]}": v for p, v in rates.items()}})
    res = pd.DataFrame(res)
    return pd.DataFrame({"metric": res.columns, "mean": res.mean().values,
                         "lo": res.quantile(.025).values, "hi": res.quantile(.975).values})


def cue_effects(long: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Share of TAK labels for headlines with and without surface cues of the guide."""
    t = item_table(long)
    t = t[t["n"] >= 2].merge(key[["text", "period"]], left_on="item_id", right_index=True)
    t["conf"] = t["text"].map(text_confidence)
    t["unread"] = t["item_id"].map(long.groupby("item_id")["nieczytelne"].mean())
    print("text confidence per period:", t.groupby("period")["conf"].mean().round(3).to_dict(),
          f"correlation with the TAK share {t['conf'].corr(t['share']):+.2f},",
          f"with the unreadable share {t['conf'].corr(t['unread']):+.2f}")
    rows = []
    for name, pattern in CUES.items():
        has = t["text"].str.contains(pattern)
        rows.append({"cue": name, "headlines": int(has.sum()), "tak_share_with": t.loc[has, "share"].mean(),
                     "tak_share_without": t.loc[~has, "share"].mean()})
    return pd.DataFrame(rows)


def controls(team: pd.DataFrame) -> pd.DataFrame:
    """Team vs class majority on the 60 control headlines from 1918-45."""
    ctrl = item_table(team[team["control"]]).merge(
        team.drop_duplicates("item_id")[["item_id", "class_tak_share"]], on="item_id")
    class_maj = (ctrl["class_tak_share"] > 0.5).astype(float)
    team_maj = ctrl["majority"].clip(0, 1).round()
    po = float((team_maj == class_maj).mean())
    pa, pb = team_maj.mean(), class_maj.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return pd.DataFrame([{
        "headlines": len(ctrl), "class_tak": int(class_maj.sum()), "agreement": po,
        "cohen_kappa": (po - pe) / (1 - pe),
        "team_tak_on_class_tak": team_maj[class_maj == 1].mean(),
        "team_tak_on_class_nie": team_maj[class_maj == 0].mean(),
        "team_tak_share": ctrl["share"].mean(), "class_tak_share": ctrl["class_tak_share"].mean()}])


def counts(labels: pd.DataFrame) -> pd.DataFrame:
    """yes / no / unreadable labels per headline; nothing about who gave them."""
    lab = labels[labels["clickbait"].notna() | (labels["nieczytelne"] == 1)]
    unread = lab["nieczytelne"] == 1
    return pd.DataFrame({"yes": (~unread & (lab["clickbait"] == 1)).groupby(lab["item_id"]).sum(),
                         "no": (~unread & (lab["clickbait"] == 0)).groupby(lab["item_id"]).sum(),
                         "unreadable": unread.groupby(lab["item_id"]).sum()}).astype(int).reset_index()


def export_counts(long, key, team, team_key):
    """Aggregated labels for the repository: enough to recompute the rates and alpha."""
    k = key.reset_index().rename(columns={"id_naglowka": "item_id", "id_korpusu": "id"})
    parts = [counts(long).merge(k[["item_id", "id", "period", "newspaper", "date", "source", "text"]],
                                on="item_id").assign(round="class")]
    if team is not None:
        tk = team_key.rename(columns={"corpus_id": "id"})
        t = counts(team).merge(tk[["item_id", "id", "period", "newspaper", "date", "source", "text", "control"]],
                               on="item_id")
        parts.append(t.assign(round=np.where(t["control"], "team control", "team")).drop(columns="control"))
    out = pd.concat(parts, ignore_index=True)
    out.loc[~out["period"].isin(PUBLIC), "text"] = ""
    cols = ["id", "round", "period", "newspaper", "date", "source", "text", "yes", "no", "unreadable"]
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    out[cols].sort_values(["round", "id"]).to_csv(COUNTS, index=False, encoding="utf-8")
    print("->", COUNTS)


def plot(rates: dict, path: Path, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    names = [n for n in PERIOD_NAMES if n in rates]
    means = [rates[n].mean() * 100 for n in names]
    cis = [boot_ci(rates[n], rng) for n in names]
    err = [[m - lo * 100 for m, (lo, _) in zip(means, cis)], [hi * 100 - m for m, (_, hi) in zip(means, cis)]]
    team = {"prl", "post1989"}  # labelled by the team, the other periods by the class
    colors = ["#eb6834" if n in team else "#2a78d6" for n in names]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar([PERIOD_NAMES[n] for n in names], means, color=colors, width=0.55, yerr=err, capsize=6)
    for i, m in enumerate(means):
        ax.text(i, m / 2, f"{m:.0f}%", ha="center", color="white", fontweight="bold")
    if team & set(names):
        ax.legend(handles=[Patch(color="#2a78d6", label="class (57 students)"),
                           Patch(color="#eb6834", label="team (3 members)")], fontsize=8, frameon=False)
    ax.set_ylabel("headlines judged clickbait (%)")
    ax.set_title("Clickbait rate by period (majority of annotators, 95% CI)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--team", type=Path, help="folder with the team's filled batches")
    ap.add_argument("--team-key", type=Path, default=ROOT / "data/batches_team/klucz_zespol.csv")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    long, files = load(args.folder)
    key = pd.read_csv(args.key).set_index("id_naglowka")
    long["period"] = long["item_id"].map(key["period"])
    filled_dir = ROOT / "data/batches_filled"
    filled_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(filled_dir / "labels_long.csv", index=False, encoding="utf-8-sig")

    # reasons only, never file names (some contain students' initials)
    dropped = files.loc[files["status"] != "kept", "status"].str.replace(r" of .*", "", regex=True)
    per_item = long[long["clickbait"].notna()].groupby("item_id").size()
    tak = long[long["clickbait"].notna()].groupby("annotator")["clickbait"].mean()
    print(f"files: {len(files)}, kept {(files['status'] == 'kept').sum()}, dropped:",
          dropped.value_counts().to_dict())
    print(f"labels: {long['clickbait'].notna().sum()}, headlines {per_item.size} of {len(key)}, "
          f"unreadable {int(long['nieczytelne'].sum())} ({long['nieczytelne'].mean():.1%}), "
          f"labels per headline median {per_item.median():.0f} ({per_item.min()}-{per_item.max()})")
    print(f"TAK share per annotator: median {tak.median():.0%} ({tak.min():.0%}-{tak.max():.0%}), "
          f"above 60%: {', '.join(tak[tak > 0.6].index) or 'none'}")
    examples = item_table(long)
    examples = examples[examples["n"] >= 3].merge(key[["text", "period"]], left_on="item_id", right_index=True)
    for p, g in examples.groupby("period"):
        for label, sub in (("TAK", g[g["share"] == 1]), ("NIE", g[g["share"] == 0])):
            print(f"all agree, {PERIOD_NAMES[p]} {label}:",
                  "; ".join(sub.sort_values("n", ascending=False)["text"].head(4)))

    agree = [agreement_row("class", "all", long)]
    agree += [agreement_row("class", PERIOD_NAMES[p], g) for p, g in long.groupby("period")]
    rate_rows, majority = [], {}
    for p, g in long.groupby("period"):
        row, majority[p] = rate_row("class", p, g, rng)
        rate_rows.append(row)
    diffs = []
    if {"interwar", "occupation"} <= set(majority):
        diffs.append(diff_row("1918-39", "1939-45", majority["interwar"], majority["occupation"], rng))
    robust = three_labels(long, rng)
    cues = cue_effects(long, key)

    team, ctrl = None, None
    if args.team:
        team = load_team(args.team, pd.read_csv(args.team_key))
        team.to_csv(filled_dir / "team_labels_long.csv", index=False, encoding="utf-8-sig")
        new = team[~team["control"]]
        agree += [agreement_row("team", "1945-89", new[new["period"] == "prl"]),
                  agreement_row("team", "1989-now", new[new["period"] == "post1989"]),
                  agreement_row("team", "controls (1918-45)", team[team["control"]]),
                  agreement_row("team", "all", team)]
        for p in ("prl", "post1989"):
            row, majority[p] = rate_row("team", p, new[new["period"] == p], rng)
            rate_rows.append(row)
        post = new[new["period"] == "post1989"]
        by_source = item_table(post).merge(post.drop_duplicates("item_id")[["item_id", "extraction"]],
                                           on="item_id")
        for s, g in by_source.groupby("extraction"):
            rate_rows.append({"round": "team", "period": "1989-now", "source": s, "headlines": len(g),
                              "majority": g["majority"].mean()})
        ctrl = controls(team)
        for a, b in (("interwar", "prl"), ("occupation", "prl"), ("post1989", "prl"), ("post1989", "interwar")):
            diffs.append(diff_row(PERIOD_NAMES[a], PERIOD_NAMES[b], majority[a], majority[b], rng))
        rz = by_source.loc[by_source["extraction"] == "rzeczpospolita", "majority"].to_numpy()
        diffs.append(diff_row("1989-now (Rzeczpospolita only)", "1945-89", rz, majority["prl"], rng))
    export_counts(long, key, team, pd.read_csv(args.team_key) if args.team else None)

    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"agreement": pd.DataFrame(agree), "clickbait_rates": pd.DataFrame(rate_rows),
              "period_differences": pd.DataFrame(diffs), "three_labels": robust, "cue_effects": cues}
    if ctrl is not None:
        tables["controls"] = ctrl
    for name, t in tables.items():
        t.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")
    plot(majority, ROOT / "reports/figures/fig9_clickbait_rate.png", rng)


if __name__ == "__main__":
    main()
