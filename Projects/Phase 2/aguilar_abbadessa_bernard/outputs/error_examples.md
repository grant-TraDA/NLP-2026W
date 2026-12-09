# Where the rule-based baseline fails (manually checked, sample seed 42)

Each case was checked by hand against the full extracted text. They motivate
the Phase 2 LLM judge: the rules match *surface patterns*, but the right label
depends on *who* did *what* and *why*.

| # | Paper | Dimension | Rule | Human | Error type |
|---|---|---|---|---|---|
| 1 | 2021.naacl-main.152 (SPLAT) | Compute | 2 | 0 | FP: hours of audio read as training time |
| 2 | 2024.naacl-long.269 | Compute | 2 | 1 | FP: dataset size from related work |
| 3 | 2021.naacl-main.276 (FUDGE) | Limitations | 2 | 0 | FP: "Advantages and Limitations" method subsection |
| 4 | 2024.naacl-long.421 | Code | 1 | 2 | FN: own code released only through a footnote URL |
| 5 | 2021.naacl-main.304 | Code | 1 | 0 | FP: only third-party repos (transformers, a SemEval dataset) |

1. **Hours of audio ≠ GPU hours** (2021.naacl-main.152). *"we randomly sample
   10 hours of audio paired with its transcripts … used to pre-train the speech
   module"*. "Pre-train" + "10 hours" fires the rule, but this is the amount of
   data. The paper reports no compute budget anywhere.
2. **Someone else's numbers** (2024.naacl-long.269). *"LibriSpeech …
   encompassing 1,000 hours of diverse audiobook recordings"* (related work).
   The only real compute information in the paper is *"performed locally using
   an NVIDIA T4 GPU"*, i.e. hardware without time, so a 1.
3. **Keyword in the wrong section** (2021.naacl-main.276). Heading *"3.1
   Advantages and Limitations"*, but the subsection lists the method's
   *advantages* ("FUDGE requires access only to P(X)…"). There is no
   limitations discussion in 2021, before any mandate.
4. **Release by footnote only** (2024.naacl-long.421). Footnote 1 attached to the
   abstract is `github.com/tianyi-lab/Cherry_LLM`, the authors' own code
   (last author's lab). There is no "available/release" wording, so the rule gives 1.
5. **Third-party links** (2021.naacl-main.304). The only repo URLs are
   `huggingface/transformers` and the SemEval-2020 Task 4 dataset. Neither is
   the authors' code or data, but the rule gives 1 (partial). The score 1 thus mixes
   "own code via footnote" (should be 2) and "cited tool" (should be 0): the rule
   cannot tell ownership.

**Not rule errors, but findings:**
- 2024.naacl-long.203 and 2024.naacl-long.281 have **no Limitations section at
  all** (0 occurrences of a heading; checked in the text), although it was
  mandatory under ARR. This is real non-compliance, hence 93% and not 100% in 2024.
- **Responsible NLP Checklist: 0/120 PDFs.** The checklist is filled at submission
  but not printed in published NAACL papers. The Anthology attaches checklists as
  separate files only for EMNLP 2025 (1,405 `type="checklist"` attachments in
  `2025.findings.xml`). Dimension 5 is not measurable from the paper text and
  needs another source or a redefinition.
- Sampling noise is large at n = 30 (95% CI about ±17 pp). Changing the seed moved
  "Code 2025" from 53% to 73%.
