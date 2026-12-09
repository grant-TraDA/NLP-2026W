"""Controlled H-a cases for applicability, study identity, and material scope."""
import unittest
from unittest.mock import Mock

from document import Paper
from document_analysis import DocumentAnalysis, load_parser
from run import analyze


TWO_STUDIES = "In Study 1, participants annotated the responses. In Study 2, participants rated the responses."
INSTRUMENT = "Read the response.\n\n1. Assign one label: correct or incorrect.\n2. Record your answer."


class HumanStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def inspect(self, *pages):
        source = [{"pdf_page": i, "text": text} for i, text in enumerate(pages, 1)]
        return DocumentAnalysis("fixture", source, self.parser).human_study_diagnostics

    def test_participants_and_author_evaluation_are_current(self):
        for text, kind in (
            ("Participants annotated the responses.", "ANNOTATION"),
            ("The authors independently rated the generated responses.", "HUMAN_EVALUATION"),
            ("The responses were annotated independently by both authors.", "ANNOTATION"),
        ):
            with self.subTest(text=text):
                result = self.inspect(text)
                study, = result["studies"]
                self.assertEqual((study["status"], study["kind"]), ("CURRENT", kind))
                self.assertEqual(study["H-a"], "UNCLEAR")

    def test_reuse_previous_study_and_model_evaluation(self):
        for text, status in (
            ("We used a previously annotated dataset.", "REUSED_DATA"),
            ("In prior work, participants annotated the prompts.", "OTHER_WORK"),
            ("We used GPT-4 to evaluate the responses.", "AUTOMATED"),
            ("Responses were evaluated by GPT-4.", "AUTOMATED"),
        ):
            with self.subTest(text=text):
                result = self.inspect(text)
                self.assertTrue(result["studies"])
                self.assertEqual({study["status"] for study in result["studies"]}, {status})
                self.assertEqual(result["H-a"]["status"], "UNCLEAR")

    def test_local_and_document_wide_negative_declarations(self):
        local = self.inspect("We did not conduct any human evaluation of the baseline.")
        self.assertEqual(local["negative_declarations"][0]["scope"], "LOCAL")
        self.assertEqual(local["H-a"]["status"], "UNCLEAR")
        global_result = self.inspect("We did not conduct any studies involving human participants.")
        self.assertTrue(global_result["negative_declarations"][0]["covers_all_human_studies"])
        self.assertEqual(global_result["H-a"]["status"], "NOT_APPLICABLE")
        evaluation_only = self.inspect("No human evaluation was conducted in this study.")
        self.assertEqual(evaluation_only["negative_declarations"][0]["scope"], "DOCUMENT")
        self.assertEqual(evaluation_only["H-a"]["status"], "UNCLEAR")
        false_negative = self.inspect("In this study, no differences between human participants were found.")
        self.assertFalse(false_negative["negative_declarations"])
        self.assertEqual(false_negative["H-a"]["status"], "UNCLEAR")

    def test_absence_of_external_annotators_or_recruitment_does_not_exclude_authors(self):
        for introduction, scope in (
            ("We did not recruit external annotators.", "EXTERNAL_ANNOTATORS_ONLY"),
            ("We did not recruit any human participants.", "RECRUITMENT_ONLY"),
        ):
            with self.subTest(scope=scope):
                result = self.inspect(introduction + " The authors independently rated the generated responses.")
                self.assertEqual(result["negative_declarations"][0]["scope"], scope)
                study, = result["studies"]
                self.assertEqual(study["status"], "CURRENT")
                self.assertNotEqual(result["H-a"]["status"], "NOT_APPLICABLE")

    def test_full_appendix_instrument_can_span_pages_and_passages(self):
        long_text = " ".join(["Use the given response and check whether it follows the source."] * 10)
        result = self.inspect(
            "Participants annotated the responses. The full annotation guidelines are in Appendix A.\n\n"
            "Appendix A: Full annotation guidelines\nRead the response. " + long_text,
            "Assign one label: correct or incorrect.\nRecord your answer.",
        )
        study, = result["studies"]
        self.assertEqual(study["H-a"], "PRESENT")
        block, = result["instruction_blocks"]
        self.assertEqual(block["appendix"], "A")
        self.assertEqual({span["page"] for span in block["spans"]}, {1, 2})
        self.assertGreater(sum(span["end"] - span["start"] for span in block["spans"]), 600)
        self.assertEqual(result["H-a"]["coverage"], "UNVERIFIED")

    def test_summary_and_a_heading_without_complete_content(self):
        result = self.inspect("We asked annotators to review 100 predictions.")
        study, = result["studies"]
        self.assertEqual(study["H-a"], "PARTIAL")
        self.assertEqual(study["materials"][0]["state"], "TASK_SUMMARY")
        result = self.inspect("Participants annotated responses. The full annotation guidelines are in Appendix A.\n"
                              "\nAppendix A: Full annotation guidelines\nRead the responses.")
        self.assertEqual(result["studies"][0]["H-a"], "PARTIAL")

    def test_isolated_instrument_and_generic_passive_are_not_promoted(self):
        result = self.inspect("Participants annotated the responses.\n\n"
                              "Task Instructions:\nRead the input. Select one answer: yes or no.")
        self.assertEqual(result["studies"][0]["H-a"], "UNCLEAR")
        self.assertIn("H_INSTRUMENT_AUDIENCE_UNRESOLVED", {item["reason"] for item in result["unresolved_links"]})
        passive = self.inspect("The labels were annotated by anonymous raters.")
        study, = passive["studies"]
        self.assertEqual(study["status"], "UNRESOLVED")

    def test_unavailable_and_available_but_unverified_material(self):
        missing = self.inspect("Participants annotated responses. The full annotation guidelines are in Appendix Z.")
        study, = missing["studies"]
        self.assertEqual(study["H-a"], "UNCLEAR")
        self.assertEqual(study["reasons"], ["H_DECISIVE_MATERIAL_UNAVAILABLE"])
        self.assertEqual(missing["material_references"][0]["state"], "UNAVAILABLE_IN_INPUT")
        present = self.inspect("Participants annotated responses. The full annotation guidelines are in Appendix A.\n"
                               "\nAppendix A\nThe table reports aggregate annotation counts.")
        self.assertEqual(present["material_references"][0]["state"], "REFERRED_AVAILABLE")
        self.assertEqual(present["studies"][0]["H-a"], "UNCLEAR")

    def test_two_studies_only_one_has_instructions(self):
        result = self.inspect(TWO_STUDIES + " The full instructions for Study 1 are in Appendix A.\n\n"
                              "Appendix A: Full instructions for Study 1\n" + INSTRUMENT)
        by_label = {study["labels"][0]: study for study in result["studies"]}
        self.assertEqual(by_label["STUDY 1"]["H-a"], "PRESENT")
        self.assertEqual(by_label["STUDY 2"]["H-a"], "UNCLEAR")
        self.assertEqual(result["H-a"]["status"], "PARTIAL")

    def test_shared_and_ambiguous_instruction_scope(self):
        result = self.inspect(TWO_STUDIES + " The same full instructions for both studies are in Appendix A.\n\n"
                              "Appendix A: Full instructions for participants\n" + INSTRUMENT)
        self.assertEqual([study["H-a"] for study in result["studies"]], ["PRESENT", "PRESENT"])
        material, = result["instruction_blocks"]
        for study in result["studies"]:
            self.assertIn(material["material_id"], {item["material_id"] for item in study["materials"]})
        ambiguous = self.inspect(TWO_STUDIES + "\n\nFull instructions for participants\n" + INSTRUMENT)
        self.assertEqual([study["H-a"] for study in ambiguous["studies"]], ["UNCLEAR", "UNCLEAR"])
        self.assertIn("H_MULTIPLE_STUDIES", {item["reason"] for item in ambiguous["unresolved_links"]})

    def test_questionnaire_and_model_prompt(self):
        result = self.inspect("We recruited participants for a survey. The complete questionnaire is in Appendix A.\n\n"
                              "Appendix A: Full questionnaire\n1. How clear was the answer?\n"
                              "Select one response: clear or unclear.")
        study, = result["studies"]
        self.assertEqual((study["kind"], study["H-a"]), ("SURVEY", "PRESENT"))
        result = self.inspect("We prompted the model to rate responses.\n\n"
                              "Appendix A: Full instructions for the LLM\n" + INSTRUMENT)
        block, = result["instruction_blocks"]
        self.assertEqual(block["audience"], "MODEL")
        self.assertIn("H_MODEL_AUDIENCE", {item["reason"] for item in result["unresolved_links"]})
        self.assertEqual(result["H-a"]["status"], "UNCLEAR")

    def test_runner_opt_in_reuses_parse_and_preserves_s1(self):
        parser = Mock(wraps=self.parser)
        paper = Paper("fixture", "development", None)
        pages = [{"pdf_page": 1, "text": "Participants annotated the responses."}]
        normal = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=self.parser)
        diagnostic = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=parser, inspect_human_studies=True)
        parser.pipe.assert_called_once()
        self.assertEqual(normal["s1"], diagnostic["s1"])
        self.assertNotIn("human_study_diagnostics", normal)
        self.assertTrue(diagnostic["human_study_diagnostics"]["studies"])


if __name__ == "__main__":
    unittest.main()
