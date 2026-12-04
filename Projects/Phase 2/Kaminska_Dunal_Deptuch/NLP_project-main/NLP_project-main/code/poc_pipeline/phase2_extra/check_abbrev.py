"""C7: list every abbreviation-like token in the report and check it against the list of abbreviations (Appendix A).

  python phase2_extra/check_abbrev.py      -> prints tokens missing from Appendix A and Appendix A entries
                                              that the report never uses; exit code 1 if either list is non-empty

A token is a word with at least two capital letters (e.g. VRAM, GPLv3, PoC, MLLMs, RQ1), or a lower-case
numeric format name such as fp16, bf16 or int4, read from the
report's .tex files and from the generated tables, after removing comments, \\cite/\\ref/\\label arguments, file
paths and verbatim blocks. Tokens listed in ALLOWED are names, not abbreviations (model and dataset names,
author names, method identifiers defined in the text) and are not required in Appendix A.
"""
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = Path(HERE).parents[2] / "documentation" / "REPORT"
FILES = ["project-phase2-report.tex", "phase2_appendix.tex", "literature_review_appendix.tex"]
# names and identifiers: not abbreviations (or defined where used as table labels)
ALLOWED = set("""
AttackViz PlotQA ChartQA ChartX CHARTOM EncQA VisDeception Misviz DePlot CALVI LLaVA InternVL InternVL3 Qwen
Kimi-VL Kimi-VL-A3B InternVL3-38B InternVL3-78B-MPO InternVL3-38B-MPO Qwen2.5-VL Qwen2.5-VL-32B Qwen2.5-VL-7B
Qwen2.5-VL-32B-Instruct Kimi-VL-A3B-Instruct InternVL3-38B-AWQ Qwen2.5-VL-32B-AWQ GPT-4o GPT-4o-mini GPT-4
GPT-4.1 GPT-6 GPT-o3 OpenAI ChatGPT Claude GitHub LaTeX TikZ PyTorch NVIDIA Kaggle MTurk McNemar McDonald
EX1 EX2 EX3 EX1--EX3 M0 M1 M2 M3 M4 B1 B2 M2-T M2-wrong RR1 RR11 FA1 FA4 RQ-a RQ-b
RR1--RR11 FA1--FA4 TODO TBD README VIS IEEE ACL EMNLP CHI TVCG DOI SAN VOES VL-T5 T5 SBERT FACT MIND MRFT
DePlot MiniCPM-V2.6-8B LLaVA-v1.6-Mistral-7B InternLM-7B Phi-4 Phi-4-5.57B Phi-3.5-Vision InternVL2-26B
Molmo-7B-D Gemini Gemma ChartAttack Apple QA-pair GNU USA US CC CW WC WW II IC BibTeX DOIs
COLLECT COMPLETE CORRECT INCORRECT READY TO XX COVID-19 ChartGemma ChartOCR DeepSeek FlashAttention InternVL2
LLaMA-4 LLaVA-NeXT-7B Qwen-VL Qwen3-VL Sentence-BERT StratifiedGroupKFold VisionTaPas vLLM PairAcc PhD
""".split())


def tokens(text):
    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", text, flags=re.S)
    text = re.sub(r"(?<!\\)%.*", " ", text)
    text = re.sub(r"\\(cite|citep|citet|newcite|ref|label|url|input|pocinput|edainput|includegraphics|edafig|"
                  r"poc|eda|texttt|href|IfFileExists|InputIfFileExists)\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    return set(re.findall(r"(?<![A-Za-z\\])[A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9]|(?<![A-Za-z\\])[A-Z]{2}", text))


LOWER_FORMAT = re.compile(r"(fp|bf|int)\d+")


def is_abbrev(t):
    return (sum(c.isupper() for c in t) >= 2 and not t.isdigit()) or bool(LOWER_FORMAT.fullmatch(t))


def entries():
    """Appendix A rows: list of (row head, tokens in the head)."""
    txt = (REPORT / "literature_review_appendix.tex").read_text()
    block = txt[txt.index("\\label{app:abbreviations}"):txt.index("\\end{longtable}")]
    block = block[block.index("\\endlastfoot"):]
    out = []
    for line in block.splitlines():
        if "&" in line and not line.lstrip().startswith(("%", "\\multicolumn")):
            head = line.split("&")[0]
            toks = set()
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-/]*", head):
                rng = re.fullmatch(r"([A-Z]+)(\d+)--\1(\d+)", t)  # RQ1--RQ3 -> RQ1 RQ2 RQ3
                toks |= ({f"{rng[1]}{i}" for i in range(int(rng[2]), int(rng[3]) + 1)} if rng else {t.rstrip("s")})
            out.append((head.strip(), toks))
    return out


def defined():
    return set().union(*(toks for _, toks in entries()))


def body_text():
    """Report text outside Appendix A (so an entry does not count as its own use)."""
    parts = []
    for f in FILES:
        txt = (REPORT / f).read_text()
        if f == "literature_review_appendix.tex":
            s = txt.index("\\label{app:abbreviations}")
            txt = txt[:s] + txt[txt.index("\\end{longtable}", s):]
        parts.append(txt)
    parts += [f.read_text() for f in sorted((REPORT / "generated").glob("tab_*.tex"))]
    parts += [f.read_text() for f in sorted((REPORT / "eda").glob("*.tex"))]
    return "\n".join(parts)


def unused():
    """Appendix A rows none of whose abbreviations occur in the rest of the report."""
    text = body_text()
    text = re.sub(r"(?<!\\)%.*", " ", text)
    out = []
    for head, toks in entries():
        keys = [k for k in toks if k not in {"etc", "and"} and not k.startswith("rightarrow")]
        if keys and not any(re.search(r"(?<![A-Za-z])" + re.escape(k), text) for k in keys):
            out.append(head)
    return out


def main():
    used = set()
    for f in FILES:
        used |= tokens((REPORT / f).read_text())
    for f in sorted((REPORT / "generated").glob("tab_*.tex")):
        used |= tokens(f.read_text())
    have = defined()
    missing = []
    for t in sorted(u for u in used if is_abbrev(u)):
        base = t[:-1] if t.endswith("s") and t[:-1].isupper() else t
        parts = re.split(r"[-/]", base)
        if base in ALLOWED or base in have or t in ALLOWED or re.fullmatch(r"(RR|FA)\d+", t):
            continue
        if all((p in have or p in ALLOWED or not is_abbrev(p)) for p in parts) and len(parts) > 1:
            continue
        missing.append(t)
    print(f"{len(missing)} token(s) not in Appendix A:", " ".join(missing) if missing else "none")
    extra = unused()
    print(f"{len(extra)} Appendix A entr{'y' if len(extra) == 1 else 'ies'} not used in the report:",
          "; ".join(extra) if extra else "none")
    return 1 if missing or extra else 0


if __name__ == "__main__":
    sys.exit(main())
