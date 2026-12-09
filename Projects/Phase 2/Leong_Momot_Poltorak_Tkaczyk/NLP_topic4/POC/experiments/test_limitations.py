"""Controlled NLP examples and integration regressions for adapted L-b."""
import unittest

from document import document_passages
from limitations import load_parser, recognize
from rules import classical


def pages(*texts):
    return [{"pdf_page": index, "text": text} for index, text in enumerate(texts, 1)]


class LimitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def labels(self, section, text, disabled=()):
        return [row["label"] for row in recognize(pages(f"{section}\n{text}"), self.parser, disabled=disabled)]

    def test_examples(self):
        for section, text, label in [
            ("Results", "Our model fails to generalize to unseen domains.", "LIMITATION"),
            ("Results", "We did not evaluate on languages other than English.", "LIMITATION"),
            ("Results", "We did not evaluate robustness on unseen domains [12].", "LIMITATION"),
            ("Results", "We only evaluated on English datasets.", "LIMITATION"),
            ("Results", "One limitation of our approach is its high memory consumption.", "LIMITATION"),
            ("Results", "Smith et al. (2022) report that their model fails on long prompts.", "NON_LIMITATION"),
            ("Results", "We note that prior studies did not evaluate multilingual robustness.", "NON_LIMITATION"),
            ("Limitations", "Our study has several limitations.", "NON_LIMITATION"),
            ("Limitations", "Previous models require substantial memory.", "NON_LIMITATION"),
            ("Limitations of Prior Work", "Evaluation was restricted to English datasets.", "NON_LIMITATION"),
            ("Limitations", "Unlike our model, BERT fails to generalize to unseen languages.", "NON_LIMITATION"),
            ("Limitations", "This model from Smith et al. (2022) fails to generalize.", "NON_LIMITATION"),
            ("Limitations", "Future work could test the model on multilingual benchmarks.", "NON_LIMITATION"),
            ("Limitations", "We will explore how to reduce the substantial memory costs.", "NON_LIMITATION"),
            ("Limitations", "However, our model remains competitive despite memory costs.", "NON_LIMITATION"),
            ("Limitations", "Our framework is not limited to specific models.", "NON_LIMITATION"),
            ("Limitations", "We introduce a new hallucination detection benchmark.", "NON_LIMITATION"),
            ("Limitations", "However, our model cannot handle long contexts.", "LIMITATION"),
            ("Results", "We train not only on English data but also on French data.", "NON_LIMITATION"),
            ("Results", "We used a single GPU for training.", "NON_LIMITATION"),
            ("Results", "We do not evaluate fairness, but future work could address it.", "LIMITATION"),
            ("Limitations", "Evaluation was restricted to English datasets.", "LIMITATION"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.labels(section, text), [label])

    def test_zone_and_context_ablation(self):
        text = "Our study has several limitations. Evaluation was restricted to English datasets."
        self.assertEqual(self.labels("Discussion", text), ["NON_LIMITATION", "LIMITATION"])
        self.assertEqual(self.labels("Discussion", text, ("zones",)), ["NON_LIMITATION", "NON_LIMITATION"])
        text = "We introduce a new model. It struggles with long prompts."
        self.assertEqual(self.labels("Results", text), ["NON_LIMITATION", "LIMITATION"])
        self.assertEqual(self.labels("Results", text, ("context",)), ["NON_LIMITATION", "NON_LIMITATION"])
        self.assertEqual(self.labels("Results", text.replace(". It", ".\n\nIt")),
                         ["NON_LIMITATION", "NON_LIMITATION"])

    def test_mixed_section(self):
        source = ("Our study has several limitations. Evaluation was restricted to English datasets. "
                  "Our method has several strengths. The system depends on tokenization.")
        results = list(recognize(pages("Strengths and Limitations\n" + source), self.parser))
        self.assertEqual([row["label"] for row in results],
                         ["NON_LIMITATION", "LIMITATION", "NON_LIMITATION", "NON_LIMITATION"])
        self.assertIn("K18_ZONE_MIXED_SECTION", results[1]["rule_ids"])
        self.assertNotIn("K18_ZONE_MIXED_SECTION", results[-1]["rule_ids"])

    def test_cross_page_locators_and_s1_aggregation(self):
        inputs = pages("Limitations\nOur method cannot handle", "long contexts.")
        decisions = list(recognize(inputs, self.parser))
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["label"], "LIMITATION")
        self.assertEqual(decisions[0]["text"], "Our method cannot handle long contexts.")
        self.assertEqual(len(decisions[0]["spans"]), 2)
        for loc, expected in zip(decisions[0]["spans"], ("Our method cannot handle", "long contexts.")):
            self.assertEqual(inputs[loc["page"] - 1]["text"][loc["start"]:loc["end"]], expected)
        result = classical(list(document_passages(inputs)), sentences=decisions)
        self.assertEqual(result["details"]["L-b"]["hit_count"], 1)
        self.assertEqual(result["criteria"]["L"], "COMPLETE")

    def test_s1_criterion_verdicts(self):
        limitation = "We did not evaluate on languages other than English."
        neutral = "We report results for the proposed method."
        cases = [
            ("Limitations", limitation, "COMPLETE"),
            ("Limitations", neutral, "PARTIAL"),
            ("Results", limitation, "PARTIAL"),
            ("Results", neutral, "UNCLEAR"),
        ]
        for section, text, expected in cases:
            with self.subTest(section=section, text=text):
                inputs = pages(f"{section}\n{text}")
                sentences = list(recognize(inputs, self.parser))
                result = classical(list(document_passages(inputs)), sentences=sentences)
                self.assertEqual(result["criteria"]["L"], expected)

    def test_predicate_ownership_and_rhetorical_role(self):
        examples = [
            ("We observe that existing methods cannot generalize.", "NON_LIMITATION", "FIELD_BACKGROUND", "BACKGROUND"),
            ("We observe that our method cannot generalize.", "LIMITATION", "CURRENT_WORK", "OWN"),
            ("Our method addresses the limitations of previous approaches.", "NON_LIMITATION", "OTHER_WORK", "CONTRAST"),
            ("Unlike previous methods, our model requires more memory.", "LIMITATION", "CURRENT_WORK", "CONTRAST"),
            ("In our previous work, we did not evaluate unseen languages.", "NON_LIMITATION", "PREVIOUS_AUTHOR_WORK",
             "OWN_PREVIOUS"),
            ("This approach cannot generalize to unseen languages.", "NON_LIMITATION", "AMBIGUOUS", "UNCLEAR"),
            ("Our approach uses decoder-only models.", "NON_LIMITATION", "CURRENT_WORK", "OWN"),
            ("We use a published algorithm to reduce hallucinations.", "NON_LIMITATION", "CURRENT_WORK", "BASIS"),
            ("We empirically show that adapting each model separately causes degradation, as shown in Table 2.",
             "LIMITATION", "CURRENT_WORK", "OWN"),
            ("We empirically show that existing methods cannot generalize, as shown in Table 2.",
             "NON_LIMITATION", "FIELD_BACKGROUND", "BACKGROUND"),
        ]
        for text, label, ownership, role in examples:
            with self.subTest(text=text):
                result, = recognize(pages(f"Related Work\n{text}"), self.parser)
                self.assertEqual((result["label"], result["ownership"], result["rhetorical_role"]),
                                 (label, ownership, role))
                for trace in result["predicate_attributions"]:
                    offset = trace["sentence_offset"]
                    self.assertTrue(result["text"][offset:].startswith(trace["predicate"]))
        result, = recognize(pages("Introduction\nPrior systems cannot handle long contexts, but "
                                  "our model also struggles with long prompts."), self.parser)
        self.assertEqual([(item["ownership"], item["accepted"]) for item in result["predicate_attributions"]],
                         [("OTHER_WORK", False), ("CURRENT_WORK", True)])

    def test_external_dependencies_and_context(self):
        for text in (
            "Our evaluation is limited by the source corpus.",
            "Bias in the public benchmark limits our evaluation.",
            "The pretrained encoder has a short context window, which reduces the coverage of our evaluation.",
            "Because the pretrained model cannot process long inputs, we excluded long documents from our evaluation.",
        ):
            with self.subTest(text=text):
                result, = recognize(pages(f"Introduction\n{text}"), self.parser)
                self.assertEqual((result["label"], result["ownership"], result["rhetorical_role"]),
                                 ("LIMITATION", "CURRENT_WORK", "BASIS"))
                self.assertTrue(any(item["accepted"] and item["inherited"] for item in result["predicate_attributions"]))
        for text, expected in (
            ("We use an external corpus. It has insufficient coverage of low-resource languages.", "OTHER_WORK"),
            ("Smith et al. (2022) propose a parser. This method cannot handle long contexts.", "OTHER_WORK"),
            ("We introduce a new model. It cannot handle long contexts.", "CURRENT_WORK"),
            ("We evaluate our model. As Smith et al. (2022) show, these models struggle with long contexts.",
             "OTHER_WORK"),
        ):
            with self.subTest(text=text):
                results = list(recognize(pages(f"Introduction\n{text}"), self.parser))
                self.assertEqual(results[-1]["ownership"], expected)
                self.assertEqual(results[-1]["label"], "LIMITATION" if expected == "CURRENT_WORK" else "NON_LIMITATION")

    def test_future_frame_and_voluntary_scope(self):
        labels = self.labels("Conclusions", "As future work, we plan to examine whether our model can "
                             "generalize, and if not, how to extend it to new languages.")
        self.assertEqual(labels, ["NON_LIMITATION"])
        result, = recognize(pages("Results\nWe limit our dataset to English news."), self.parser)
        self.assertEqual(result["label"], "LIMITATION")
        self.assertFalse(any(item["inherited"] for item in result["predicate_attributions"]))

    def test_attribution_ablation_preserves_sentence_ids(self):
        inputs = pages("Results\nWe introduce a model. It cannot process long prompts. "
                       "We evaluate with decoder-only models.")
        active = list(recognize(inputs, self.parser))
        ablated = list(recognize(inputs, self.parser, disabled=("attribution",)))
        self.assertEqual([row["sentence_id"] for row in active], [row["sentence_id"] for row in ablated])
        self.assertEqual(active[-1]["label"], "NON_LIMITATION")
        self.assertEqual(ablated[-1]["label"], "LIMITATION")
        self.assertNotIn("ownership", ablated[-1])


if __name__ == "__main__":
    unittest.main()
