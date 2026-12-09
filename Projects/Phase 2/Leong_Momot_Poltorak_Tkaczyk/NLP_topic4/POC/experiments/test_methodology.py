"""Controlled cases for S1's shared, predicate-level methodology diagnostics."""
import unittest
from unittest.mock import Mock

from document import Paper
from document_analysis import DocumentAnalysis, load_parser
from run import analyze


class MethodologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def document(self, *texts):
        pages = [{"pdf_page": index, "text": text} for index, text in enumerate(texts, 1)]
        return DocumentAnalysis("fixture", pages, self.parser)

    def test_training_actor_modality_and_voice(self):
        for text, actor, mode, voice, targets in (
            ("We fine-tune BERT on MNLI.", "CURRENT_WORK", "ASSERTED", "ACTIVE", {"BERT", "MNLI"}),
            ("Smith et al. trained BERT on MNLI.", "OTHER_WORK", "ASSERTED", "ACTIVE", {"BERT", "MNLI"}),
            ("We plan to fine-tune BERT.", "CURRENT_WORK", "PLANNED", "ACTIVE", {"BERT"}),
            ("BERT was fine-tuned on MNLI.", "AMBIGUOUS", "ASSERTED", "PASSIVE", {"BERT", "MNLI"}),
            ("BERT was trained on MNLI by us.", "CURRENT_WORK", "ASSERTED", "PASSIVE", {"BERT", "MNLI"}),
            ("We could train BERT.", "CURRENT_WORK", "HYPOTHETICAL", "ACTIVE", {"BERT"}),
            ("We may train BERT.", "CURRENT_WORK", "UNCERTAIN", "ACTIVE", {"BERT"}),
        ):
            with self.subTest(text=text):
                fact, = self.document(text).methodology_facts
                self.assertEqual((fact["action"], fact["actor"], fact["modality"], fact["voice"]),
                                 ("TRAIN", actor, mode, voice))
                self.assertEqual({item["text"] for item in fact["scope"]["targets"]}, targets)

    def test_negated_scope_and_explicit_global(self):
        cases = (
            ("We did not tune the baseline model.", "TUNE", "LOCAL", "the baseline model"),
            ("No human evaluation was performed for the baseline.", "EVALUATE", "LOCAL", "the baseline"),
            ("No human evaluation was conducted in this study.", "EVALUATE", "DOCUMENT", None),
            ("In this study, no human evaluation was performed for the baseline.", "EVALUATE", "LOCAL", "the baseline"),
        )
        for text, action, level, target in cases:
            with self.subTest(text=text):
                fact, = self.document(text).methodology_facts
                self.assertEqual((fact["action"], fact["polarity"], fact["scope"]["level"]), (action, "NEGATED", level))
                self.assertEqual([item["text"] for item in fact["scope"]["targets"]], [target] if target else [])

    def test_settings_trial_selection_and_values(self):
        trial, selection = self.document(
            "We tested learning rates of 1e-3 and 1e-4. We selected 1e-4."
        ).methodology_facts
        self.assertEqual((trial["action"], trial["setting_status"], trial["setting_values"]),
                         ("SET", "TRIED", ["1e-3", "1e-4"]))
        self.assertEqual((selection["action"], selection["setting_status"], selection["setting_values"]),
                         ("SET", "SELECTED", ["1e-4"]))
        self.assertEqual(selection["setting_source_fact_id"], trial["fact_id"])
        self.assertIn(trial["sentence_id"], selection["evidence_ids"])
        fact, = self.document("We set the temperature to zero.").methodology_facts
        self.assertEqual(fact["setting_values"], ["zero"])

    def test_unique_and_ambiguous_adjacent_references(self):
        for text, level in (
            ("We use MNLI. This dataset was split into training and test sets.", "LOCAL"),
            ("We use MNLI and SNLI. This dataset was split into training and test sets.", "UNRESOLVED"),
            ("We use MNLI.\n\nThis dataset was split into training and test sets.", "UNRESOLVED"),
        ):
            with self.subTest(text=text):
                use, split = self.document(text).methodology_facts
                self.assertEqual((use["action"], split["action"], split["scope"]["level"]), ("USE", "SPLIT", level))
                if level == "LOCAL":
                    self.assertEqual(split["scope"]["targets"][0]["text"], "MNLI")
                    self.assertEqual(split["evidence_ids"], [split["sentence_id"], use["sentence_id"]])
        use, split = self.document(
            "We use MNLI. The text is in English. This dataset was split into training and test sets."
        ).methodology_facts
        self.assertEqual(split["scope"]["method"], "MF_SCOPE_PARAGRAPH_REFERENCE")
        self.assertEqual(split["evidence_ids"], [split["sentence_id"], use["sentence_id"]])

    def test_group_scope_and_explicit_exception(self):
        general, local = self.document("All models use AdamW. For BERT, we instead use SGD.").methodology_facts
        self.assertEqual(general["scope"]["level"], "GROUP")
        self.assertEqual(local["scope"]["level"], "LOCAL")
        self.assertEqual(local["scope"]["targets"][0]["text"], "BERT")
        self.assertTrue(local["scope"]["override"])

    def test_coordination_and_negation_stay_local(self):
        for text, expected in (
            ("We did not tune BERT but evaluated it.", [("TUNE", "NEGATED"), ("EVALUATE", "AFFIRMED")]),
            ("We did not train or tune BERT.", [("TRAIN", "NEGATED"), ("TUNE", "NEGATED")]),
            ("We trained BERT and evaluated RoBERTa.", [("TRAIN", "AFFIRMED"), ("EVALUATE", "AFFIRMED")]),
            ("We did not evaluate MNLI, but we tuned BERT.", [("EVALUATE", "NEGATED"), ("TUNE", "AFFIRMED")]),
        ):
            with self.subTest(text=text):
                facts = self.document(text).methodology_facts
                self.assertEqual([(fact["action"], fact["polarity"]) for fact in facts], expected)

    def test_other_activities_and_instruction_audience(self):
        facts = self.document(
            "We created a benchmark. We ran inference on the test set. "
            "We annotated the examples. The authors independently rated the generated responses. "
            "We asked the annotators to rate responses. We instructed the model to output JSON."
        ).methodology_facts
        self.assertEqual([fact["action"] for fact in facts[:4]], ["CREATE", "INFERENCE", "ANNOTATE", "EVALUATE"])
        self.assertEqual(facts[3]["actor"], "CURRENT_WORK")
        instructions = [fact for fact in facts if fact["action"] == "INSTRUCT"]
        self.assertEqual([fact["audience"] for fact in instructions], ["HUMAN", "MODEL"])
        self.assertTrue(any(argument["role"] == "instruction" for argument in instructions[0]["arguments"]))
        self.assertEqual(facts[5]["modality"], "UNCERTAIN")

    def test_runner_opt_in_reuses_parse_and_keeps_s1_report(self):
        text = "We trained the Atlas model on\nthe Atlas dataset [15]."
        pages = [{"pdf_page": 1, "text": text}]
        paper = Paper("fixture", "development", None)
        parser = Mock(wraps=self.parser)
        result = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=parser, inspect_facts=True)
        parser.pipe.assert_called_once()
        baseline = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=self.parser)
        self.assertEqual(result["s1"], baseline["s1"])
        self.assertNotIn("methodology_facts", baseline)
        fact, = result["methodology_facts"]
        sentence, = result["s1"]["sentences"]
        self.assertEqual(fact["evidence_ids"], [sentence["sentence_id"]])
        self.assertEqual(fact["spans"], sentence["spans"])
        registry_ids = {entity["entity_id"] for entity in result["s1"]["entity_registry"]["entities"]}
        for argument in [item for item in fact["arguments"] if item["role"] in {"object", "on"}]:
            self.assertTrue(argument["entity_ids"])
            self.assertLessEqual(set(argument["entity_ids"]), registry_ids)
            where, = argument["spans"]
            self.assertEqual(text[where["start"]:where["end"]], argument["text"])


if __name__ == "__main__":
    unittest.main()
