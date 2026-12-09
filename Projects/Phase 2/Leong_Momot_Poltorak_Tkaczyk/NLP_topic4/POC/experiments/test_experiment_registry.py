"""Controlled cases for the experimental E setup and D-to-experiment links."""
import unittest
from unittest.mock import Mock

from document import Paper
from document_analysis import DocumentAnalysis, load_parser
from run import analyze


TRAIN = "We train the Atlas model on the Nova dataset."
BASELINE = "We train the Falcon model on the Nova dataset as a baseline."
TWO_MODELS = "We train the Atlas model and the Falcon model on the Nova dataset."


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def inspect(self, text):
        return DocumentAnalysis("fixture", [{"pdf_page": 1, "text": text}], self.parser).experiment_diagnostics

    def test_split_and_procedure_link_across_sections(self):
        output = self.inspect("Methods\n" + TRAIN + "\n\nAppendix A\n"
                              "We split the Nova dataset into training and test sets.")
        experiment, = output["experiments"]
        self.assertEqual(experiment["details"]["E-a"]["status"], "PRESENT")
        self.assertEqual({entry["kind"] for entry in experiment["setup_evidence"]}, {"procedure", "split"})
        self.assertEqual({entry["section"] for entry in experiment["setup_evidence"]}, {"Methods", "Appendix A"})

    def test_zero_shot_has_an_inference_procedure(self):
        experiment, = self.inspect("We evaluate the Atlas model zero-shot on the Nova test set.")["experiments"]
        self.assertEqual(experiment["details"]["E-a"]["status"], "PRESENT")
        self.assertEqual(set(experiment["modes"]), {"ZERO_SHOT", "INFERENCE"})
        self.assertNotIn("learning_rate", experiment["profiles"]["INFERENCE"])
        zero_shot, = self.inspect("We evaluate the Atlas model zero-shot on the Nova test set. "
                                  "We use AdamW.")["experiments"]
        self.assertEqual(zero_shot["details"]["E-c"]["status"], "UNCLEAR")

    def test_shared_split_and_group_without_cartesian_product(self):
        split = " We split the Nova dataset into training and test sets."
        grouped, = self.inspect(TWO_MODELS + split)["experiments"]
        self.assertEqual(len(grouped["settings"]), 2)
        self.assertEqual(grouped["details"]["E-a"]["status"], "PRESENT")
        separate = self.inspect(TRAIN + " " + BASELINE + split)["experiments"]
        self.assertEqual(len(separate), 2)
        self.assertEqual([item["details"]["E-a"]["status"] for item in separate], ["PRESENT", "PRESENT"])
        for item in separate:
            self.assertTrue(any(entry["association"] == "EX_SHARED_DATASET" for entry in item["setup_evidence"]))

    def test_local_and_explicit_global_absence_of_search(self):
        prefix = TRAIN + " " + BASELINE
        control, baseline = self.inspect(prefix + " We did not tune the baseline.")["experiments"]
        self.assertEqual(control["details"]["E-b"]["status"], "UNCLEAR")
        self.assertEqual(baseline["details"]["E-b"]["status"], "PRESENT")
        for item in self.inspect(prefix + " We did not tune any model.")["experiments"]:
            self.assertEqual(item["details"]["E-b"]["status"], "PRESENT")
            self.assertTrue(any(obs["association"] == "EX_GROUP_SCOPE" for obs in item["setup_evidence"]))

    def test_search_method_and_setting_require_independent_evidence(self):
        experiment, = self.inspect(TRAIN + " We ran a grid search for Atlas.")["experiments"]
        self.assertEqual((experiment["details"]["E-b"]["status"], experiment["details"]["E-c"]["status"]),
                         ("PRESENT", "UNCLEAR"))
        mention, = self.inspect(TRAIN + " We tuned the Atlas model.")["experiments"]
        self.assertEqual(mention["details"]["E-b"]["status"], "PARTIAL")
        experiment, = self.inspect(TRAIN + " We tested learning rates of 1e-3 and 1e-4. We selected 1e-4.")["experiments"]
        self.assertEqual([entry["state"] for entry in experiment["setup_evidence"] if entry["kind"] == "setting"],
                         ["TRIED", "SELECTED"])
        setting, = experiment["settings"][0]["settings"]
        self.assertEqual((setting["parameter"], setting["values"]), ("learning_rate", ["1e-4"]))

    def test_group_settings_exception_and_conflict(self):
        experiment, = self.inspect(TWO_MODELS + " All models use AdamW. For Atlas, we instead use SGD.")["experiments"]
        by_key = {item["key"]: item["name"] for item in experiment["targets"]}
        effective = {by_key[item["member_key"]]: item["settings"][0]["values"] for item in experiment["settings"]}
        self.assertEqual(effective, {"Atlas": ["SGD"], "Falcon": ["AdamW"]})
        conflict, = self.inspect(TRAIN + " We use AdamW. We use SGD.")["experiments"]
        self.assertEqual(conflict["settings"][0]["conflicting_parameters"], ["optimizer"])

    def test_default_requires_a_specific_version_and_setting(self):
        prefix = "We run inference with the Atlas model on the Nova dataset. "
        for suffix, state in (
            ("We use the default beam size in Transformers 4.37.2.", "DEFAULT_IDENTIFIABLE"),
            ("We use the default beam size.", "DEFAULT_UNIDENTIFIED"),
            ("We use the default temperature of 0.7.", "DEFAULT_UNIDENTIFIED"),
        ):
            with self.subTest(suffix=suffix):
                experiment, = self.inspect(prefix + suffix)["experiments"]
                evidence, = [item for item in experiment["setup_evidence"] if item["kind"] == "setting"]
                self.assertEqual(evidence["state"], state)

    def test_prompt_decoding_and_external_settings(self):
        text = ('We evaluate the Atlas model zero-shot on the Nova dataset. '
                'We use the prompt: "Choose one answer." We use greedy decoding. '
                'Smith et al. used the optimizer AdamW.')
        experiment, = self.inspect(text)["experiments"]
        self.assertEqual({setting["parameter"]: setting["values"] for setting in experiment["settings"][0]["settings"]},
                         {"prompt": ["Choose one answer."], "decoding": ["greedy decoding"]})

    def test_related_work_and_ambiguous_procedure(self):
        related = self.inspect("Related Work\nPrevious studies trained the Atlas model on the Nova dataset.")
        self.assertTrue(all(item["role"] == "OTHER_WORK" for item in related["experiments"]))
        self.assertFalse(related["artifact_updates"])
        text = TRAIN + " We train the Falcon model on the Nova dataset. We use AdamW."
        output = self.inspect(text)
        self.assertEqual(len(output["experiments"]), 2)
        self.assertIn("EX_MULTIPLE_SETUP_CANDIDATES", [item["reason"] for item in output["unassigned_setup"]])
        self.assertTrue(all(item["details"]["E-c"]["status"] == "UNCLEAR" for item in output["experiments"]))

    def test_caption_and_reclassification_require_an_actually_linked_typed_artifact(self):
        main = ("Methods\n" + TRAIN + "\nResults\n"
                "We evaluate the Atlas model on the public Nova dataset [1].\n"
                "References\n[1] Doe. 2020. Nova dataset.")
        output = self.inspect(main)
        experiment, = output["experiments"]
        self.assertEqual(experiment["role"], "MAIN")
        nova = next(item for item in output["artifact_diagnostics"]["artifacts"] if item["name"] == "Nova")
        self.assertEqual(nova["qualification"], "QUALIFIED")
        self.assertEqual(nova["type_support"], "NOMINAL")
        self.assertTrue(any(update["artifact_id"] == nova["artifact_id"] for update in output["artifact_updates"]))
        caption, = self.inspect("Methods\n" + TRAIN + "\nResults\nTable 1: Main results for Atlas.")["experiments"]
        self.assertEqual(caption["role"], "MAIN")
        self.assertTrue(any(item.get("rule_id") == "EX_EXPLICIT_CAPTION" for item in caption["role_evidence"]))

    def test_runner_opt_in_reuses_parse_and_preserves_s1(self):
        parser = Mock(wraps=self.parser)
        paper = Paper("fixture", "development", None)
        pages = [{"pdf_page": 1, "text": TRAIN}]
        normal = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=self.parser)
        diagnostic = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=parser, inspect_experiments=True)
        parser.pipe.assert_called_once()
        self.assertEqual(normal["s1"], diagnostic["s1"])
        self.assertNotIn("experiment_diagnostics", normal)
        self.assertTrue(diagnostic["experiment_diagnostics"]["experiments"])
        self.assertIn("artifact_diagnostics", diagnostic)


if __name__ == "__main__":
    unittest.main()
