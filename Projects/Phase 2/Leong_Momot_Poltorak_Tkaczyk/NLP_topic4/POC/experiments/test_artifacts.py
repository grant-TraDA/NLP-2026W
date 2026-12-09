"""Controlled cases for experimental D-a/D-b evidence and source locators."""
import unittest
from unittest.mock import Mock

from document import Paper
from document_analysis import DocumentAnalysis, load_parser
from run import analyze


REFERENCES = ("\nReferences\n[1] Doe. 2020. Dataset design.\n[2] Smith. 2021. Software.\n"
              "[3] Lee. 2020. Model.\n[4] Perez. 2019. Architecture.")


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def inspect(self, body, bibliography=REFERENCES):
        pages = [{"pdf_page": 1, "text": body + bibliography}]
        return DocumentAnalysis("fixture", pages, self.parser).artifact_diagnostics

    def test_bare_name_and_unique_adjacent_provenance(self):
        for body, kind in (
            ("We use MNLI [1].", None),
            ("We use MNLI. This dataset was introduced in [1].", "DATASET"),
        ):
            with self.subTest(body=body):
                output = self.inspect(body)
                item, = output["artifacts"]
                self.assertEqual((item["name"], item["type"], item["use"], item["source_status"]),
                                 ("MNLI", kind, "SUPPORTED", "ASSIGNED"))
                self.assertEqual(item["qualification"], "UNRESOLVED")
                pointer, = item["sources"]
                span, = pointer["spans"]
                self.assertEqual(body[span["start"]:span["end"]], "[1]")
                self.assertEqual(pointer["reference_ids"], [output["reference_entries"][0]["reference_id"]])

    def test_separate_and_competing_citations(self):
        cases = (
            ("We use MNLI [1] and SQuAD [2].", [("[1]", "ASSIGNED"), ("[2]", "ASSIGNED")]),
            ("We use MNLI and SQuAD [1].", [("[1]", "AMBIGUOUS"), ("[1]", "AMBIGUOUS")]),
            ("We use MNLI and SQuAD. This dataset was introduced in [1].",
             [("[1]", "AMBIGUOUS"), ("[1]", "AMBIGUOUS")]),
        )
        for body, expected in cases:
            with self.subTest(body=body):
                artifacts = sorted(self.inspect(body)["artifacts"], key=lambda item: item["name"])
                self.assertEqual([item["name"] for item in artifacts], ["MNLI", "SQuAD"])
                self.assertEqual([(item["sources"][0]["text"], item["source_status"]) for item in artifacts], expected)

    def test_method_and_tokenizer_citations_do_not_attach_to_the_dataset(self):
        for clause in ("the tokenization method of Smith et al. [2]", "the Smith tokenizer [2]"):
            with self.subTest(clause=clause):
                artifacts = self.inspect(f"We use MNLI with {clause}.")["artifacts"]
                item = next(artifact for artifact in artifacts if artifact["name"] == "MNLI")
                self.assertFalse(item["sources"])
                self.assertEqual(item["source_status"], "UNRESOLVED")

    def test_usage_creation_and_comparison(self):
        prior, = self.inspect("Previous studies used MNLI [1].")["artifacts"]
        self.assertEqual((prior["use"], prior["source_status"]), ("UNRESOLVED", "ASSIGNED"))
        for body in ("We did not use the Atlas dataset [1].", "We may use the Atlas dataset [1]."):
            item, = self.inspect(body)["artifacts"]
            self.assertEqual(item["use"], "UNRESOLVED")
        items = self.inspect("We construct a new dataset from MNLI [1].")["artifacts"]
        output = next(item for item in items if item["origin"] == "DERIVED")
        source = next(item for item in items if item["name"] == "MNLI")
        self.assertEqual((output["qualification"], output["sources"]), ("OUT_OF_SCOPE", []))
        self.assertEqual((source["origin"], source["use"], source["source_status"]),
                         ("EXISTING", "SUPPORTED", "ASSIGNED"))
        comparison = self.inspect("We compare against BERT-base [3].")["artifacts"]
        self.assertTrue(comparison)
        self.assertTrue(all(item["use"] == "UNRESOLVED" for item in comparison))

    def test_model_weights_and_unnamed_candidate(self):
        scratch, = self.inspect("We train BERT from scratch.")["artifacts"]
        self.assertEqual((scratch["weights"], scratch["qualification"]), ("SCRATCH", "OUT_OF_SCOPE"))
        weights = next(item for item in self.inspect("We initialize our encoder with BERT-base pretrained weights [3].")[
            "artifacts"] if item["name"] == "BERT-base")
        self.assertEqual((weights["weights"], weights["version"], weights["source_status"]),
                         ("PRETRAINED", "base", "ASSIGNED"))
        architecture, = self.inspect("We adopt the Transformer architecture [4].")["artifacts"]
        self.assertEqual((architecture["weights"], architecture["qualification"]), ("ARCHITECTURE", "OUT_OF_SCOPE"))
        adapted, = self.inspect("We fine-tune RoBERTa-large.")["artifacts"]
        self.assertEqual((adapted["name"], adapted["use"], adapted["weights"], adapted["source_status"]),
                         ("RoBERTa-large", "SUPPORTED", "PRETRAINED", "UNRESOLVED"))
        unnamed, = self.inspect("We use a pretrained encoder.")["artifacts"]
        self.assertEqual((unnamed["name"], unnamed["use"], unnamed["weights"]), (None, "SUPPORTED", "PRETRAINED"))

    def test_source_in_other_section_and_versions(self):
        output = self.inspect("Methods\nWe train on the Atlas dataset.\nDiscussion\nAtlas was introduced in [1].")
        atlas, = [item for item in output["artifacts"] if item["name"] == "Atlas"]
        self.assertEqual(atlas["source_status"], "ASSIGNED")
        self.assertEqual({mention["section"] for mention in atlas["mentions"]}, {"Methods", "Discussion"})
        self.assertEqual(atlas["artifact_id"], atlas["entity_id"])
        output = self.inspect("We use Atlas dataset v1.0 [1] and Atlas dataset v2.0 [2].")
        variants = [item for item in output["artifacts"] if item["name"] == "Atlas"]
        self.assertEqual({item["version"] for item in variants}, {"v1.0", "v2.0"})
        self.assertEqual({item["version"]: [source["text"] for source in item["sources"]]
                          for item in variants}, {"v1.0": ["[1]"], "v2.0": ["[2]"]})
        release, = self.inspect("We use the official release of the Atlas-v2 dataset.", "")["artifacts"]
        self.assertEqual((release["name"], release["version"], release["source_status"]),
                         ("Atlas-v2", "v2", "ASSIGNED"))
        self.assertEqual(release["sources"][0]["kind"], "NAMED_RELEASE")

    def test_reference_resolution_pointer_and_missing_material(self):
        cases = (
            ("We use the Atlas dataset (Doe, 2020).", REFERENCES, "ASSIGNED"),
            ("We use the Atlas dataset (Doe, 2020).", REFERENCES + "\n[5] Doe. 2020. Other study.", "AMBIGUOUS"),
            ("We use the Atlas dataset [9].", REFERENCES, "UNRESOLVED"),
            ("We use the Atlas dataset [9].", "", "UNAVAILABLE"),
            ("We use the Atlas dataset (https://example.org/atlas).", "", "ASSIGNED"),
            ("We use the Atlas dataset 10.1234/atlas.2.", "", "ASSIGNED"),
        )
        for body, refs, status in cases:
            with self.subTest(body=body, status=status):
                item, = self.inspect(body, refs)["artifacts"]
                self.assertEqual(item["source_status"], status)
        self.assertTrue(self.inspect("The model details are provided in the supplementary material.", "")[
            "unavailable_material"])

    def test_explicit_origin_with_author_inside_the_clause(self):
        body = "We use the public Atlas dataset. Atlas was released by Doe [1]."
        item, = self.inspect(body)["artifacts"]
        self.assertEqual(item["source_status"], "ASSIGNED")
        self.assertIn("DA_EXPLICIT_PROVENANCE", item["sources"][0]["rule_ids"])

    def test_author_year_reference_with_two_named_authors(self):
        body = "We use the Atlas dataset (Patel and Green, 2022)."
        refs = "\nReferences\nAlex Patel and Dana Green. 2022. The Atlas dataset."
        output = self.inspect(body, refs)
        item, = output["artifacts"]
        self.assertEqual(item["source_status"], "ASSIGNED")
        self.assertEqual(item["sources"][0]["reference_ids"], [output["reference_entries"][0]["reference_id"]])

    def test_qualification_is_independent_of_source_and_inventory_coverage(self):
        for citation, status in (("[1]", "ASSIGNED"), ("[9]", "UNRESOLVED")):
            output = self.inspect(f"In our main experiments, we evaluate on the public Atlas dataset {citation}.")
            item = next(item for item in output["artifacts"] if item["name"] == "Atlas")
            self.assertEqual((item["qualification"], item["source_status"]), ("QUALIFIED", status))
            self.assertEqual((output["details"]["D-a"]["status"], output["details"]["D-a"]["coverage"]),
                             ("UNCLEAR", "UNVERIFIED"))
        self.assertEqual(self.inspect("We report the results.", "")["details"]["D-b"]["status"], "UNCLEAR")

    def test_runner_opt_in_reuses_parse_and_preserves_s1(self):
        parser = Mock(wraps=self.parser)
        paper = Paper("fixture", "development", None)
        pages = [{"pdf_page": 1, "text": "We use MNLI [1]." + REFERENCES}]
        normal = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=self.parser)
        diagnostic = analyze(paper, pages, "cache", 3, None, None, {"s1"}, lb_parser=parser, inspect_artifacts=True)
        self.assertEqual(normal["s1"], diagnostic["s1"])
        self.assertNotIn("artifact_diagnostics", normal)
        self.assertTrue(diagnostic["artifact_diagnostics"]["artifacts"])
        self.assertEqual(parser.pipe.call_count, 2)  # Body and bibliography, one pass for each.


if __name__ == "__main__":
    unittest.main()
