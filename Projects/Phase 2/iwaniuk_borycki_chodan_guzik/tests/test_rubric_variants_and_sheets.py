"""No-examples rubric variant (no-leak ablation) and seeded annotation-sheet order."""

import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from emnlp_audit import paths
from emnlp_audit.analysis.validation import prompt_example_units
from emnlp_audit.annotation.sheets import assign_pairs, build_annotation_rows, paper_order
from emnlp_audit.evaluators import llm
from emnlp_audit.files import load_rubric
from emnlp_audit.rubric_variants import (ANTHOLOGY_ID_RE, EXAMPLE_FIELDS, build_noexamples_file, check_derived_file,
                                         verify_noexamples)


class NoExamplesRubricTest(unittest.TestCase):
    def setUp(self):
        self.source = load_rubric("2.0.0")
        self.target, self.text, self.derived = build_noexamples_file("2.0.0")

    def test_removes_every_example_and_anthology_id(self):
        self.assertEqual(self.derived["rubric_version"], "2.0.0_noexamples")
        for item in self.derived["items"]:
            for f in EXAMPLE_FIELDS:
                self.assertNotIn(f, item)
        self.assertEqual(ANTHOLOGY_ID_RE.findall(json.dumps(self.derived["items"])), [])
        self.assertEqual(prompt_example_units(self.derived), set())
        self.assertGreater(len(prompt_example_units(self.source)), 30)  # the source cites pilot papers
        self.assertEqual(verify_noexamples(self.source, self.derived), [])
        self.assertNotIn("HCP Open Access", json.dumps(self.derived["items"]))

    def test_keeps_definitions_rules_and_trees(self):
        src = {it["item_id"]: it for it in self.source["items"]}
        for item in self.derived["items"]:
            s = src[item["item_id"]]
            self.assertEqual(set(item), set(s) - set(EXAMPLE_FIELDS))
            for key in item:
                if key == "decision_tree" and item["item_id"] == "I5_asset_licensing":
                    self.assertEqual(len(item[key]), len(s[key]))
                    continue
                self.assertEqual(item[key], s[key], f"{item['item_id']}.{key} changed")
        self.assertEqual(self.derived["evidence_status_definitions"], self.source["evidence_status_definitions"])
        self.assertEqual(self.derived["derived_from"]["rubric_version"], "2.0.0")
        # the schema (item ids) is identical, so records/validation are comparable
        self.assertEqual(llm.response_json_schema(self.derived), llm.response_json_schema(self.source))

    def test_file_on_disk_is_generator_output_and_hand_edits_are_refused(self):
        self.assertEqual(self.target.read_text(encoding="utf-8"), self.text)
        info = check_derived_file("2.0.0_noexamples")
        self.assertEqual(info["rubric_examples"], "none")
        self.assertEqual(check_derived_file("2.0.0")["rubric_examples"], "all")
        tmp = Path(tempfile.mkdtemp())
        old = paths.RUBRIC_DIR
        try:
            shutil.copy(old / "rubric_v2.0.0.json", tmp / "rubric_v2.0.0.json")
            (tmp / "rubric_v2.0.0_noexamples.json").write_text(self.text.replace("Limitations", "Limits", 1),
                                                               encoding="utf-8")
            paths.RUBRIC_DIR = tmp
            with self.assertRaises(SystemExit):
                check_derived_file("2.0.0_noexamples")
        finally:
            paths.RUBRIC_DIR = old
            shutil.rmtree(tmp)

    def test_prompt_is_shorter_and_has_no_pilot_quotes(self):
        template = llm.load_prompt_template("llm_eval_v2.txt")
        paper = {"anthology_id": "[REDACTED]", "year": 2022, "track": "Main", "title": "[REDACTED]"}
        full = llm.build_prompt(template, paper, "text", self.source)
        none = llm.build_prompt(template, paper, "text", self.derived)
        self.assertLess(len(none), len(full) * 0.7)
        self.assertIn("2022.emnlp-main.282", full)
        self.assertNotIn("2022.emnlp-main.282", none)


class SheetOrderTest(unittest.TestCase):
    PAPERS = [{"anthology_id": f"{y}.emnlp-main.{k}", "year": y, "track": "Main" if k % 3 else "Findings",
               "title": f"T{y}{k}", "pdf_url": "u"} for y in range(2020, 2027) for k in range(1, 7)]
    RUBRIC = {"items": [{"item_id": "I1_x", "name": "x", "policy_mandate_years": []},
                        {"item_id": "I2_y", "name": "y", "policy_mandate_years": []}]}

    def test_seeded_shuffle_keeps_rows_and_assignment(self):
        asg = assign_pairs(self.PAPERS, seed=2026)
        base = build_annotation_rows(self.PAPERS, self.RUBRIC, "dev", "d", asg)
        shuf = build_annotation_rows(self.PAPERS, self.RUBRIC, "dev", "d", asg, order_seed=7)
        again = build_annotation_rows(self.PAPERS, self.RUBRIC, "dev", "d", asg, order_seed=7)
        key = lambda r: tuple(sorted(r.items()))  # noqa: E731
        self.assertEqual(Counter(map(key, base)), Counter(map(key, shuf)))
        self.assertEqual(shuf, again)
        # time-logging column (R1.2-d): last column, empty in a fresh sheet
        self.assertEqual(list(shuf[0])[-2:], ["notes", "minutes_spent"])
        self.assertTrue(all(r["minutes_spent"] == "" for r in shuf))
        self.assertNotEqual([r["anthology_id"] for r in base], [r["anthology_id"] for r in shuf])
        order = paper_order(self.PAPERS, 7)
        self.assertEqual(sorted(order), list(range(len(self.PAPERS))))
        self.assertEqual(paper_order(self.PAPERS, None), list(range(len(self.PAPERS))))
        years = [self.PAPERS[i]["year"] for i in order]
        self.assertNotEqual(years, sorted(years))
        # within a paper: annotator_1 rows first, then annotator_2 (A/B order used by IAA is unchanged)
        first = [r for r in shuf if r["anthology_id"] == shuf[0]["anthology_id"]]
        a = next(x for x in asg if x["anthology_id"] == shuf[0]["anthology_id"])
        self.assertEqual([r["annotator_name"] for r in first], [a["annotator_1"]] * 2 + [a["annotator_2"]] * 2)


if __name__ == "__main__":
    unittest.main()


class AugmentedSampleAndBootstrapTest(unittest.TestCase):
    """auto_1400-style superset design, nested-split leakage check, unstratified primary bootstrap."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old = paths.SAMPLES_DIR
        paths.SAMPLES_DIR = self.tmp
        self.manifest = [{"anthology_id": f"{y}.{'emnlp-main' if t == 'Main' else 'findings-emnlp'}.{k}", "year": y,
                          "track": t, "title": f"T {y} {t} {k}"}
                         for y in (2020, 2021) for t, n in (("Main", 60), ("Findings", 40)) for k in range(n)]

    def tearDown(self):
        paths.SAMPLES_DIR = self.old
        shutil.rmtree(self.tmp)

    def test_superset_is_proportional_disjoint_and_contains_base(self):
        from emnlp_audit.corpus.overlap import split_overlap
        from emnlp_audit.corpus.sampling import build_augmented_sample_file, build_sample_file
        from emnlp_audit.files import write_json
        write_json(self.tmp / "dev.json", build_sample_file(self.manifest, [2020, 2021], 5, 1, "dev"))
        write_json(self.tmp / "eda.json", build_sample_file(self.manifest, [2020, 2021], 10, 2, "eda"))
        obj = build_augmented_sample_file(self.manifest, [2020, 2021], 40, 3, "auto", "eda")
        again = build_augmented_sample_file(self.manifest, [2020, 2021], 40, 3, "auto", "eda")
        self.assertEqual(obj["papers"], again["papers"])
        ids = {p["anthology_id"] for p in obj["papers"]}
        eda = {p["anthology_id"] for p in read_json_list(self.tmp / "eda.json")}
        dev = {p["anthology_id"] for p in read_json_list(self.tmp / "dev.json")}
        self.assertEqual(len(ids), 80)
        self.assertTrue(eda <= ids)
        self.assertFalse(ids & dev)
        al = obj["metadata"]["allocation"]["2020"]
        self.assertEqual((al["Main"]["n"], al["Findings"]["n"]), (24, 16))  # 40 x 60/100, 40 x 40/100
        self.assertAlmostEqual(al["Main"]["inclusion_probability"], 24 / 60, places=5)
        self.assertEqual(al["Main"]["n_from_base"] + al["Main"]["n_extra"], 24)
        splits = {"dev": read_json_list(self.tmp / "dev.json"), "eda": read_json_list(self.tmp / "eda.json"),
                  "auto": obj["papers"]}
        ok = split_overlap(splits, nested={"auto": ["eda"]})
        self.assertFalse(ok["any_leakage"])
        self.assertTrue(ok["nested"]["auto__contains__eda"]["fully_contained"])
        self.assertTrue(split_overlap(splits)["any_leakage"])  # undeclared superset = leakage

    def test_primary_bootstrap_is_unstratified(self):
        from emnlp_audit.analysis.validation import bootstrap_cis
        meta = {f"p{i}": {"year": 2020 + i // 2, "track": "Main" if i % 2 else "Findings"} for i in range(8)}
        pairs = [{"anthology_id": a, "item_id": "I1", "year": m["year"], "reference": "adequately_reported",
                  "evaluator": "adequately_reported" if i % 3 else "not_reported"}
                 for i, (a, m) in enumerate(sorted(meta.items()))]
        u = bootstrap_cis(pairs, meta, n_boot=300, seed=1)
        s = bootstrap_cis(pairs, meta, n_boot=300, seed=1, stratified=True)
        self.assertEqual(u["strata"], {"all": 8})
        self.assertFalse(u["stratified"])
        self.assertTrue(s["stratified"])
        self.assertEqual(u["point_estimates"], s["point_estimates"])


def read_json_list(path):
    from emnlp_audit.corpus.sampling import sample_papers
    return sample_papers(json.loads(Path(path).read_text(encoding="utf-8")))
