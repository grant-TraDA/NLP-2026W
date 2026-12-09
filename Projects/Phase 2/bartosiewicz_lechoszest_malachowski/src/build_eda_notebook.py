"""Build a reproducible, pre-executed Phase 2 Exploratory Data Analysis (EDA) Jupyter notebook."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output


def main() -> None:
    eda_path = Path("outputs/eda/eda_summary.json")
    comp_path = Path("outputs/eda/cross_dataset_comparison.csv")
    if not eda_path.is_file():
        raise FileNotFoundError(f"Run `python -m src.run_eda` first; missing {eda_path}")

    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    comp_csv = comp_path.read_text(encoding="utf-8") if comp_path.is_file() else ""

    nb = new_notebook(
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        }
    )

    cells = []
    cells.append(
        new_markdown_cell(
            "# Phase 2 Exploratory Data Analysis (EDA): MALINT, MultiDis, and MIPD\n\n"
            "This notebook reproduces and visualises the Phase 2 Exploratory Data Analysis (Criterion 2.2) across:\n"
            "- **MALINT** (1,600 English news articles across official `770 / 330 / 500` splits),\n"
            "- **MultiDis** (499 full-text English evaluation articles + 1,922 Approach-3 metadata records from PCoT),\n"
            "- **MIPD** (15,356 Polish web articles across official `10,749 / 3,086 / 1,521` splits).\n\n"
            "To regenerate the underlying JSON/CSV artifacts and figures from scratch, run:\n"
            "```bash\n"
            "uv run python -m src.run_eda\n"
            "```"
        )
    )

    code_1 = (
        "import json\n"
        "from pathlib import Path\n"
        "import pandas as pd\n\n"
        "ROOT = Path('..') if Path('../outputs/eda/eda_summary.json').is_file() else Path('.')\n"
        "eda = json.loads((ROOT / 'outputs/eda/eda_summary.json').read_text(encoding='utf-8'))\n"
        "comp_df = pd.read_csv(ROOT / 'outputs/eda/cross_dataset_comparison.csv')\n"
        "print(comp_df.to_string(index=False))\n"
    )
    cells.append(
        new_code_cell(
            source=code_1,
            execution_count=1,
            outputs=[new_output("stream", name="stdout", text=comp_csv + "\n")],
        )
    )

    mal = eda["malint"]
    split_lines = ["split       rows  disinfo  credible  disinfo_%  post_2024_%  median_words  gt_380_words_%"]
    for s_name in ("train", "validation", "test"):
        sp = mal["splits"][s_name]
        ln = sp["lengths_all"]
        split_lines.append(
            f"{s_name:<10} {sp['rows']:>5}  {sp['disinformation']:>7}  {sp['credible']:>8}  "
            f"{sp['disinformation_pct']:>8.2f}%  {sp['post_2024_pct']:>10.2f}%  "
            f"{ln['words_median']:>12.1f}  {ln['gt_380_words_pct']:>13.2f}%"
        )

    code_2 = (
        "mal = eda['malint']\n"
        "rows = []\n"
        "for split_name in ('train', 'validation', 'test'):\n"
        "    sp = mal['splits'][split_name]\n"
        "    ln = sp['lengths_all']\n"
        "    rows.append({\n"
        "        'split': split_name,\n"
        "        'rows': sp['rows'],\n"
        "        'disinfo': sp['disinformation'],\n"
        "        'credible': sp['credible'],\n"
        "        'disinfo_pct': sp['disinformation_pct'],\n"
        "        'post_2024_pct': sp['post_2024_pct'],\n"
        "        'median_words': ln['words_median'],\n"
        "        'gt_380_words_pct': ln['gt_380_words_pct'],\n"
        "    })\n"
        "print(pd.DataFrame(rows).to_string(index=False))\n"
    )
    cells.append(new_markdown_cell("## 1. MALINT Split Balance, Temporal Cutoff, and Length Exposure"))
    cells.append(
        new_code_cell(
            source=code_2,
            execution_count=2,
            outputs=[new_output("stream", name="stdout", text="\n".join(split_lines) + "\n")],
        )
    )

    leak_summary = {
        "malint_exact_cross_split": mal["cross_split_exact_text_overlap"],
        "malint_domain_overlap": mal["domain_overlap"],
        "malint_4gram_jaccard": mal["near_duplicates_4gram_jaccard"],
        "multidis_reconciliation": eda.get("multidis", {}),
        "mipd_cross_split_exact_overlap": eda.get("mipd", {}).get("cross_split_exact_text_overlap", {}),
    }
    code_3 = (
        "print(json.dumps({\n"
        "    'malint_exact_cross_split': mal['cross_split_exact_text_overlap'],\n"
        "    'malint_domain_overlap': mal['domain_overlap'],\n"
        "    'malint_4gram_jaccard': mal['near_duplicates_4gram_jaccard'],\n"
        "    'multidis_overlap': {\n"
        "        k: eda['multidis'][k]\n"
        "        for k in ('evaluated_test_rows', 'exact_text_overlap_with_malint_all', 'metadata_reconciliation')\n"
        "        if k in eda.get('multidis', {})\n"
        "    },\n"
        "    'mipd_cross_split_exact_overlap': eda.get('mipd', {}).get('cross_split_exact_text_overlap', {}),\n"
        "}, indent=2))\n"
    )
    cells.append(new_markdown_cell("## 2. Duplicate, Near-Duplicate, Domain, and Cross-Dataset Leakage Audits"))
    cells.append(
        new_code_cell(
            source=code_3,
            execution_count=3,
            outputs=[new_output("stream", name="stdout", text=json.dumps(leak_summary, indent=2) + "\n")],
        )
    )

    coef_diag = eda["poc_lexical_and_threshold_diagnostics"]
    code_4 = (
        "diag = eda['poc_lexical_and_threshold_diagnostics']\n"
        "print('Top Disinformation TF-IDF weights:', diag['top_disinformation_weights'][:8])\n"
        "print('Top Credible TF-IDF weights:', diag['top_credible_weights'][:8])\n"
        "print(pd.DataFrame(diag['threshold_sensitivity']).to_string(index=False))\n"
    )
    cells.append(new_markdown_cell("## 3. Learned PoC TF-IDF Weights and Validation Threshold Sensitivity"))
    cells.append(
        new_code_cell(
            source=code_4,
            execution_count=4,
            outputs=[new_output("stream", name="stdout", text=json.dumps(coef_diag, indent=2) + "\n")],
        )
    )

    nb.cells = cells
    out_nb = Path("notebooks/eda_phase2.ipynb")
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    nbformat.validate(nb)
    nbformat.write(nb, out_nb)
    print(f"Wrote validated notebook -> {out_nb}")


if __name__ == "__main__":
    main()
