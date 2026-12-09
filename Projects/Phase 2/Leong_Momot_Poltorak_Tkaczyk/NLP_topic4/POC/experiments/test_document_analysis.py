"""S1 integration tests for shared text, syntax, locators, and context."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from attribution import arguments, discourse_agent
from document import document_passages, read_pages
from document_analysis import DocumentAnalysis, SourceSpan, load_parser
from rules import classical, classical_document


def pages(*texts):
    return [{"pdf_page": number, "text": text} for number, text in enumerate(texts, 1)]


class DocumentAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def test_numeric_citations_and_reusable_syntax(self):
        examples = (
            "We use MNIST [1].",
            "We use MNIST. This dataset was introduced in [1].",
            "We evaluate our model using the decoding method of Smith et al. [2].",
            "We did not tune the baseline model.",
            "The authors independently evaluated the generated responses.",
            "We could test a larger model in future work.",
        )
        text = "\n\n".join(examples)
        document = DocumentAnalysis("control", pages(text), self.parser)
        use, mention, source, decoding, tune, evaluate, plan = document.sentences
        self.assertEqual(document.paper_id, "control")
        for row, citation in ((use, "[1]"), (source, "[1]"), (decoding, "[2]")):
            with self.subTest(sentence=row.raw_text):
                offset = row.raw_text.index(citation)
                self.assertEqual(len(row.parse_text), len(row.raw_text))
                self.assertEqual(row.parse_text[offset:offset + len(citation)], " " * len(citation))
                location, = row.pdf_spans(offset, offset + len(citation))
                self.assertEqual(text[location.start:location.end], citation)
        mnist = next(token for token in arguments(use.span.root) if token.text == "MNIST")
        offset = mnist.idx - use.parse_start
        self.assertEqual(use.raw_text[offset:offset + len(mnist)], "MNIST")
        self.assertIs(document.neighbors(mention.sentence_id)[1], source)
        self.assertEqual(document.paragraph(mention.paragraph_id), (mention, source))
        self.assertEqual(tune.span.root.lemma_, "tune")
        self.assertTrue(any(token.dep_ == "neg" and token.text == "not" for token in tune.span.root.children))
        self.assertEqual(discourse_agent(evaluate.span.root).lemma_, "author")
        self.assertIn("responses", [token.text for token in arguments(evaluate.span.root)])
        self.assertEqual(plan.span.root.lemma_, "test")
        self.assertTrue(any(token.tag_ == "MD" and token.text == "could" for token in plan.span.root.children))

    def test_masking_and_cross_page_offsets_with_missing_headings(self):
        inputs = pages("We evaluate our model on", "CIFAR-10 [15].", "Hidden author declaration.",
                       "The authors evaluated the responses.")
        for row in inputs:
            row["checklist_masked"] = row["pdf_page"] == 3
        with TemporaryDirectory() as temporary:
            cache = Path(temporary) / "pages.json"
            cache.write_text(json.dumps(inputs))
            visible, _ = read_pages(cache)
        self.assertEqual([page["pdf_page"] for page in visible], [1, 2, 4])
        document = DocumentAnalysis("control", inputs, self.parser)
        first, last = document.sentences
        self.assertTrue(all("Hidden" not in item.text for item in (*document.blocks, *document.passages)))
        self.assertEqual(first.section, "Front matter")
        self.assertEqual(first.raw_text, "We evaluate our model on CIFAR-10 [15].")
        self.assertEqual(first.sentence_id, "p1:0-24+p2:0-14")
        self.assertEqual(first.pdf_spans(21, 33), (SourceSpan(1, 21, 24), SourceSpan(2, 0, 8)))
        citation = first.raw_text.index("[15]")
        self.assertEqual(first.pdf_spans(citation, citation + 4), (SourceSpan(2, 9, 13),))
        self.assertEqual(first.parse_text[citation:citation + 4], "    ")
        self.assertNotEqual(first.paragraph_id, last.paragraph_id)
        self.assertEqual(document.neighbors(first.sentence_id), (None, last))

    def test_neighbors_stay_available_across_legacy_passages(self):
        long_sentence = "We " + "carefully " * 87 + "ran tests."
        document = DocumentAnalysis("control", pages(f"Methods\n{long_sentence} We report each score."),
                                    self.parser, stride_words=90)
        heading, first_passage, second_passage = document.passages
        first, second = document.sentences
        self.assertEqual(heading.kind, "heading")
        self.assertEqual(document.sentences_for(first_passage), (first,))
        self.assertEqual(document.sentences_for(second_passage), (second,))
        self.assertEqual(document.neighbors(first.sentence_id), (None, second))
        self.assertEqual(document.neighbors(second.sentence_id), (first, None))
        self.assertEqual(document.paragraph(first.paragraph_id), (first, second))

    def test_shared_syntax_registry_and_rule_evidence(self):
        inputs = pages("Methods\nWe use the pretrained Atlas model [7]. "
                       "We evaluate on the MNIST dataset [1]. We train on the MNIST dataset. "
                       "We compare against the Atlas model. We trained on the training set. "
                       "We did not perform hyperparameter tuning. We set the learning rate to 0.0001. "
                       "Annotators were asked to review 100 predictions.")
        parser = Mock(wraps=self.parser)
        document = DocumentAnalysis("control", inputs, parser)
        result = classical_document(document)
        baseline = classical(list(document_passages(inputs)))
        for detail, status in (("D-a", "PARTIAL"), ("D-b", "PARTIAL"), ("E-a", "PARTIAL"),
                               ("E-b", "PRESENT"), ("E-c", "PARTIAL"), ("H-a", "PARTIAL")):
            with self.subTest(detail=detail):
                actual = result["details"][detail]
                self.assertEqual(actual["status"], status)
                self.assertEqual(actual, baseline["details"][detail])
                self.assertTrue(actual["evidence"])
                for evidence in actual["evidence"]:
                    passage = next(item for item in document.passages if item.passage_id == evidence["passage_id"])
                    self.assertTrue(document.sentences_for(passage))
        registry = document.entity_registry
        self.assertIs(registry, result["entity_registry"])
        named = {entity["canonical_name"]: entity for entity in registry["entities"]}
        for name, kind, roles in (
            ("MNIST", "DATASET", {"TRAINING_RESOURCE", "EVALUATION_RESOURCE"}),
            ("Atlas", "MODEL", {"COMPONENT", "COMPARATOR"}),
        ):
            entity = named[name]
            self.assertEqual(entity["type"], kind)
            self.assertEqual(set(entity["roles"]), roles)
            self.assertGreaterEqual(len(entity["mentions"]), 2)
            for mention in entity["mentions"]:
                location, = mention["spans"]
                self.assertEqual(inputs[0]["text"][location["start"]:location["end"]], mention["text"])
        parser.pipe.assert_called_once()

    def test_legacy_s1_only_needs_passages(self):
        inputs = pages("Limitations\nWe only evaluated on English datasets.")
        document = DocumentAnalysis("control", inputs)
        self.assertEqual(classical_document(document), classical(list(document_passages(inputs))))
        with self.assertRaisesRegex(ValueError, "requires a spaCy parser"):
            _ = document.sentences
