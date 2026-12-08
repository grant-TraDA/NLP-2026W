"""Anonymisation, parse flags, sampling, leakage, annotator assignment, stability, bootstrap, validation."""

import unittest
from collections import Counter

from emnlp_audit.analysis.bootstrap import bootstrap, effective_strata
from emnlp_audit.analysis.stability import fleiss_kappa, majority, stability_report
from emnlp_audit.analysis.stats import wilson_ci
from emnlp_audit.analysis.validation import (disagreement_direction, error_rates, full_validation, macro_f1,
                                             prompt_example_overlap, prompt_example_units, quotes_overlap)
from emnlp_audit.annotation.sheets import TEAM, assign_pairs, assignment_summary
from emnlp_audit.corpus.overlap import manifest_duplicates, normalize_title, split_overlap
from emnlp_audit.corpus.sampling import draw_proportional_sample, largest_remainder_allocation
from emnlp_audit.evaluators import rules
from emnlp_audit.parsing.anonymize import FOOTER_PLACEHOLDER, HEADER_PLACEHOLDER, anonymize_text
from emnlp_audit.parsing.diagnostics import compute_diagnostics
from emnlp_audit.parsing.pii import redact_emails

BODY = ("We study the problem of reporting in natural language processing papers and we find that the "
        "results are robust. ") * 120


def parsed(text, pages=4, status="ok"):
    return {"status": status, "full_text": text, "num_pages": pages, "num_pages_kept": pages,
            "checklist_excluded_from_page": None, "checklist_chars_removed": 0, "parser": "test"}


class AnonymizationTest(unittest.TestCase):
    PAPER = {"anthology_id": "2020.emnlp-main.656", "title": "Queens are Powerful too: Mitigating Gender Bias",
             "authors": "Emily Dinan; Angela Fan; Jason Weston"}
    TEXT = ("\n--- [PAGE 1] ---\nProceedings of the 2020 Conference on Empirical Methods in Natural Language "
            "Processing, pages 8173–8188,\nNovember 16–20, 2020. c⃝2020 Association for Computational Linguistics\n"
            "Queens are Powerful too: Mitigating Gender Bias\nEmily Dinan∗, Angela Fan, Jason Weston\n"
            "Facebook AI Research\n[EMAIL_REDACTED]\nAbstract\nSocial biases are reflected in models.\n"
            "\n--- [PAGE 2] ---\nAs shown by Dinan et al. and in Emily Dinan, Angela\nFan (2019), see 2020.emnlp-main.656.\n")

    def test_header_footer_names_title_and_id_removed(self):
        out, info = anonymize_text(self.TEXT, self.PAPER)
        self.assertIn(HEADER_PLACEHOLDER, out)
        self.assertNotIn("Facebook AI Research", out)
        self.assertNotIn("8173", out)
        self.assertNotIn("Emily Dinan", out)
        self.assertNotIn("Angela\nFan", out)
        self.assertNotIn("2020.emnlp-main.656", out)
        self.assertIn("Abstract\nSocial biases", out)
        self.assertIn("--- [PAGE 2] ---", out)
        self.assertEqual(info["header_method"], "abstract_heading")
        self.assertTrue(info["footer_redacted"])
        self.assertGreaterEqual(info["author_mentions_redacted"], 2)
        self.assertNotIn(FOOTER_PLACEHOLDER, out.split("Abstract")[1])  # footer was inside the header block

    def test_fallback_to_introduction_heading(self):
        text = "\n--- [PAGE 1] ---\nSome Title\nA. Author\n1\nIntroduction\nBody text.\n"
        out, info = anonymize_text(text, {"anthology_id": "x", "title": "", "authors": ""})
        self.assertEqual(info["header_method"], "introduction_heading")
        self.assertNotIn("A. Author", out)
        self.assertIn("Introduction\nBody text.", out)

    def test_grouped_emails_redacted(self):
        self.assertEqual(redact_emails("{a.b,c}@duke.edu x"), "[EMAIL_REDACTED] x")


class ParseFlagTest(unittest.TestCase):
    def full(self, body, extra=""):
        return f"\n--- [PAGE 1] ---\nTitle\nAbstract\n{body}\n--- [PAGE 2] ---\nLimitations\n{body}\nReferences\nA. B. 2020.{extra}"

    def test_ok_and_headings(self):
        d = compute_diagnostics(parsed(self.full(BODY, "\nA\nAdditional Results\nmore text")))
        self.assertEqual(d["parse_flag"], "ok")
        self.assertTrue(d["has_limitations_heading"])
        self.assertTrue(d["has_references"])
        self.assertTrue(d["has_appendix"])
        self.assertFalse(d["parse_suspect"])

    def test_failed_low_text_garbled_and_missing_refs(self):
        self.assertEqual(compute_diagnostics(parsed("", status="missing_pdf"))["parse_flag"], "failed")
        self.assertEqual(compute_diagnostics(parsed(self.full("short text"), pages=10))["parse_flag"],
                         "suspect_low_text")
        garbled = " ".join(["�� x9 ~~ ##"] * 3000)
        self.assertEqual(compute_diagnostics(parsed(self.full(garbled)))["parse_flag"], "suspect_garbled")
        no_refs = f"\n--- [PAGE 1] ---\nAbstract\n{BODY}"
        d = compute_diagnostics(parsed(no_refs, pages=2))
        self.assertEqual(d["parse_flag"], "missing_references")
        self.assertTrue(d["parse_suspect"])

    def test_partial_page_loss(self):
        p = parsed(self.full(BODY), pages=10)
        p["page_chars"] = [4000] * 6 + [50] * 4
        self.assertEqual(compute_diagnostics(p)["parse_flag"], "suspect_partial")
        p["page_chars"] = [4000] * 8 + [50] * 2  # a couple of full-page figures is normal
        self.assertEqual(compute_diagnostics(p)["parse_flag"], "ok")

    def test_suspect_parse_propagates_as_uncertain_in_rules(self):
        rubric = {"items": [{"item_id": "I4_computational_budget", "policy_mandate_years": [2024]}]}
        paper = {"anthology_id": "p", "year": 2024, "track": "Main"}
        good = rules.evaluate_paper(paper, parsed(self.full(BODY)), rubric)[0]
        self.assertEqual(good["evidence_status"], "not_reported")
        bad = rules.evaluate_paper(paper, parsed(f"\n--- [PAGE 1] ---\nAbstract\n{BODY}", pages=2), rubric)[0]
        self.assertEqual(bad["evidence_status"], "uncertain")
        self.assertEqual(bad["derived_compliance"], "Uncertain")


class SamplingTest(unittest.TestCase):
    def manifest(self):
        papers = []
        for year, (n_main, n_find) in {2020: (751, 447), 2023: (1047, 1059)}.items():
            papers += [{"anthology_id": f"{year}.main.{i}", "year": year, "track": "Main", "title": f"M{year}{i}"}
                       for i in range(n_main)]
            papers += [{"anthology_id": f"{year}.find.{i}", "year": year, "track": "Findings", "title": f"F{year}{i}"}
                       for i in range(n_find)]
        return papers

    def test_largest_remainder(self):
        self.assertEqual(largest_remainder_allocation(10, {"Main": 751, "Findings": 447}), {"Main": 6, "Findings": 4})
        self.assertEqual(largest_remainder_allocation(10, {"Main": 1047, "Findings": 1059}), {"Main": 5, "Findings": 5})
        self.assertEqual(largest_remainder_allocation(2, {"Main": 999, "Findings": 1}), {"Main": 1, "Findings": 1})
        self.assertEqual(largest_remainder_allocation(5, {"Main": 10, "Findings": 0}), {"Main": 5, "Findings": 0})

    def test_disjoint_proportional_and_deterministic(self):
        m = self.manifest()
        dev = draw_proportional_sample(m, [2020, 2023], 10, 43, "dev", exclude_ids=set())
        test = draw_proportional_sample(m, [2020, 2023], 20, 44, "test", exclude_ids={p["anthology_id"] for p in dev})
        self.assertFalse({p["anthology_id"] for p in dev} & {p["anthology_id"] for p in test})
        c = Counter((p["year"], p["track"]) for p in test)
        self.assertEqual(c[(2020, "Main")], 13)
        self.assertEqual(c[(2020, "Findings")], 7)
        self.assertEqual(c[(2023, "Main")], 10)
        again = draw_proportional_sample(m, [2020, 2023], 10, 43, "dev", exclude_ids=set())
        self.assertEqual([p["anthology_id"] for p in dev], [p["anthology_id"] for p in again])
        p0 = next(p for p in test if p["year"] == 2020 and p["track"] == "Main")
        self.assertAlmostEqual(p0["inclusion_probability"], round(13 / 751, 6))


class LeakageTest(unittest.TestCase):
    def test_normalize_and_detect(self):
        self.assertEqual(normalize_title("BERT: Pre-training — Déjà vu!"), "bert pre training deja vu")
        manifest = [
            {"anthology_id": "2021.emnlp-main.1", "year": 2021, "track": "Main", "title": "Same Title"},
            {"anthology_id": "2021.findings-emnlp.9", "year": 2021, "track": "Findings", "title": "same title."},
            {"anthology_id": "2022.emnlp-main.5", "year": 2022, "track": "Main", "title": "Other"},
        ]
        dup = manifest_duplicates(manifest)
        self.assertEqual(dup["n_duplicate_title_groups"], 1)
        self.assertEqual(dup["duplicate_title_groups"][0]["kind"], "same_year_main_and_findings")
        ovl = split_overlap({"a": manifest[:1], "b": manifest[1:2], "c": manifest[2:]}, manifest)
        self.assertTrue(ovl["any_leakage"])
        self.assertEqual(ovl["pairwise"]["a__b"]["shared_normalized_titles"], ["same title"])
        self.assertEqual(ovl["pairwise"]["a__c"]["shared_anthology_ids"], [])
        clean = split_overlap({"a": manifest[:1], "c": manifest[2:]})
        self.assertFalse(clean["any_leakage"])


class AssignmentTest(unittest.TestCase):
    def test_balanced_and_crossed(self):
        papers = [{"anthology_id": f"{y}.{t}.{i}", "year": y, "track": t}
                  for y in range(2020, 2027) for t, n in (("Main", 6), ("Findings", 4)) for i in range(n)]
        rows = assign_pairs(papers, seed=2026)
        self.assertEqual(len(rows), 70)
        summary = assignment_summary(rows)
        loads = list(summary["papers_per_annotator"].values())
        self.assertEqual(sum(loads), 140)
        self.assertLessEqual(max(loads) - min(loads), 1)
        self.assertEqual(len(summary["pairs"]), 6)
        for pid, tracks in summary["pair_x_track"].items():
            self.assertGreater(tracks.get("Main", 0), 0, pid)
            self.assertGreater(tracks.get("Findings", 0), 0, pid)
        for r in rows:
            self.assertNotEqual(r["annotator_1"], r["annotator_2"])
            self.assertIn(r["annotator_1"], TEAM)
        self.assertEqual(rows, assign_pairs(papers, seed=2026))


class StabilityTest(unittest.TestCase):
    def test_fleiss_and_majority(self):
        self.assertEqual(fleiss_kappa([["a", "a", "a"], ["b", "b", "b"]]), 1.0)
        self.assertLess(fleiss_kappa([["a", "b", "a"], ["b", "a", "b"], ["a", "b", "b"]]), 0.0)
        self.assertEqual(majority(["a", "a", "b"]), ("a", False))
        self.assertEqual(majority(["a", "b"]), ("uncertain", True))

    def test_flip_rate(self):
        def recs(labels):
            return [{"anthology_id": f"p{i}", "item_id": "I1", "year": 2020, "track": "Main",
                     "evidence_status": s} for i, s in enumerate(labels)]
        runs = {"r1": recs(["a", "a", "b", "b"]), "r2": recs(["a", "a", "b", "a"]), "r3": recs(["a", "a", "b", "b"])}
        rep = stability_report(runs)
        self.assertEqual(rep["overall"]["n_units"], 4)
        self.assertEqual(rep["overall"]["n_any_disagreement"], 1)
        self.assertEqual(rep["per_item"]["I1"]["flip_rate"], 0.25)
        self.assertEqual([u["majority"] for u in rep["units"]], ["a", "a", "b", "b"])


class BootstrapAndValidationTest(unittest.TestCase):
    META = {f"p{y}{t}": {"year": y, "track": t} for y in (2020, 2021, 2024) for t in ("Main", "Findings")}

    def grouped_and_evals(self):
        grouped, evals = {}, []
        statuses = ["adequately_reported", "not_reported", "explicitly_reported_inadequate"]
        for i, aid in enumerate(sorted(self.META)):
            for j, iid in enumerate(("I1", "I2")):
                gold = statuses[(i + j) % 3]
                pred = gold if (i + j) % 4 else "not_reported"
                grouped[(aid, iid)] = [("A", gold), ("B", gold)]
                evals.append({"anthology_id": aid, "item_id": iid, "evidence_status": pred,
                              "evidence_quote": "we trained on four GPUs for ten hours", "location": "Page 3"})
        return grouped, evals

    def test_strata_collapse(self):
        strata = effective_strata(self.META)
        self.assertEqual(set(strata), {"2020", "2021", "2024"})  # 1 paper per year x track -> merged per year

    def test_bootstrap_deterministic(self):
        grouped, evals = self.grouped_and_evals()
        a = full_validation(grouped, evals, {}, self.META, n_boot=200, seed=7)["bootstrap"]
        b = full_validation(grouped, evals, {}, self.META, n_boot=200, seed=7)["bootstrap"]
        c = full_validation(grouped, evals, {}, self.META, n_boot=200, seed=8)["bootstrap"]
        self.assertEqual(a, b)
        self.assertNotEqual(a["cis"], c["cis"])
        ci = a["cis"]["overall.pooled_raw_agreement"]
        self.assertLessEqual(ci["ci95_low"], a["point_estimates"]["overall.pooled_raw_agreement"])

    def test_bootstrap_generic(self):
        out = bootstrap({"s": ["x", "y"]}, lambda d: {"share_x": d.count("x") / len(d)}, n_boot=500, seed=1)
        self.assertGreaterEqual(out["share_x"]["ci95_low"], 0.0)
        self.assertLessEqual(out["share_x"]["ci95_high"], 1.0)

    def test_error_rates_direction_and_quotes(self):
        pairs = [
            {"anthology_id": "a", "item_id": "I1", "year": 2020, "reference": "not_reported", "evaluator": "adequately_reported"},
            {"anthology_id": "b", "item_id": "I1", "year": 2024, "reference": "adequately_reported", "evaluator": "adequately_reported"},
            {"anthology_id": "c", "item_id": "I1", "year": 2024, "reference": "adequately_reported", "evaluator": "uncertain"},
        ]
        er = error_rates(pairs)
        self.assertEqual(er["by_period"]["2020-2021"]["pooled"]["rate"], 1.0)
        self.assertEqual(er["by_period"]["2022-2026"]["pooled"]["k"], 1)
        d = disagreement_direction(pairs)
        self.assertEqual(d["by_year"]["2020"]["evaluator_higher"], 1)
        self.assertEqual(d["by_year"]["2024"]["other_non_ordinal"], 1)
        self.assertTrue(quotes_overlap("We trained on four A100 GPUs for ten hours.",
                                       "In total, we trained on four A100 GPUs for ten hours on our cluster"))
        self.assertFalse(quotes_overlap("We trained on GPUs.", "The dataset is released under CC BY 4.0."))
        self.assertEqual(wilson_ci(0, 10)[0], 0.0)


class ReviewFixesTest(unittest.TestCase):
    def test_macro_f1_variants(self):
        # Reference uses only 'a'; the evaluator wrongly predicts 'b' once.
        m = macro_f1(["a", "a", "a", "a"], ["a", "a", "a", "b"])
        self.assertEqual(m["macro_f1"], 0.8571)  # over reference classes: F1(a) = 6/7
        self.assertEqual(m["macro_f1_all_labels"], 0.4286)  # (6/7 + 0) / 2, scikit-learn default
        self.assertLessEqual(m["macro_f1_all_labels"], m["macro_f1"])

    def test_prompt_example_overlap(self):
        rubric = {"rubric_version": "x", "items": [
            {"item_id": "I1", "positive_examples": [{"anthology_id": "2022.emnlp-main.282"}]},
            {"item_id": "I2", "boundary_examples": [{"description": "as in `2025.findings-emnlp.1117`"}]}]}
        self.assertEqual(prompt_example_units(rubric),
                         {("2022.emnlp-main.282", "I1"), ("2025.findings-emnlp.1117", "I2")})
        pairs = [{"anthology_id": "2022.emnlp-main.282", "item_id": "I1", "reference": "x", "evaluator": "x"},
                 {"anthology_id": "2022.emnlp-main.282", "item_id": "I2", "reference": "x", "evaluator": "y"},
                 {"anthology_id": "2020.emnlp-main.1", "item_id": "I1", "reference": "y", "evaluator": "y"}]
        ov = prompt_example_overlap(pairs, rubric)
        self.assertEqual(ov["cited_as_example"]["n_units"], 1)
        self.assertEqual(ov["not_cited"]["n_units"], 2)
        self.assertEqual(ov["not_cited"]["raw_agreement"]["k"], 1)

    def test_download_split_flags_checksum_mismatch(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from emnlp_audit import paths
        from emnlp_audit.corpus import anthology
        from emnlp_audit.files import read_csv, write_csv

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(paths, "PDF_CHECKSUMS_DIR", Path(tmp)), \
                    mock.patch.object(anthology, "download_pdf",
                                      side_effect=lambda p: {"anthology_id": p["anthology_id"], "sha256": "new",
                                                             "status": "existing", "bytes": 1}):
                write_csv(Path(tmp) / "s.csv", [{"anthology_id": "a", "sha256": "old"}, {"anthology_id": "b", "sha256": "new"}])
                rows = anthology.download_split([{"anthology_id": "a"}, {"anthology_id": "b"}], "s", delay_sec=0)
                self.assertIn("differs from recorded old", rows[0]["status"])
                self.assertEqual(rows[1]["status"], "existing")
                self.assertEqual(len(read_csv(Path(tmp) / "s.csv")), 2)


if __name__ == "__main__":
    unittest.main()
