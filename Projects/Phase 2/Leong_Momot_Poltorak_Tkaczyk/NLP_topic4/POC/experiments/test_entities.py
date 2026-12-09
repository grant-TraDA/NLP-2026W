"""Controlled cases for the diagnostic S1 entity registry."""
import unittest

from entities import EntityRegistry
from limitations import load_parser, recognize


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def register(self, *texts):
        pages = [{"pdf_page": index, "text": text} for index, text in enumerate(texts, 1)]
        registry = EntityRegistry("fixture")
        decisions = list(recognize(pages, self.parser, entity_registry=registry))
        for entity in registry.export()["entities"]:
            for mention in entity["mentions"]:
                original = " ".join(pages[span["page"] - 1]["text"][span["start"]:span["end"]]
                                    for span in mention["spans"])
                self.assertEqual(original, mention["text"])
        self.assertEqual(decisions, list(recognize(pages, self.parser)))
        return registry.export()

    def test_exact_names_and_distinct_same_type_datasets(self):
        text = ("Results\nWe introduce our model TinyNet and evaluate it on the external Atlas dataset. "
                "We also evaluate on the Orion dataset. TinyNet handles long inputs. "
                "The dataset may be noisy.")
        result = self.register(text)
        named = {entry["canonical_name"]: entry for entry in result["entities"]}
        self.assertEqual(named["TinyNet"]["ownership"], "CURRENT_WORK")
        self.assertEqual(len(named["TinyNet"]["mentions"]), 2)
        self.assertEqual(named["Atlas"]["ownership"], "OTHER_WORK")
        self.assertIn("EVALUATION_RESOURCE", named["Atlas"]["roles"])
        self.assertNotEqual(named["Atlas"]["entity_id"], named["Orion"]["entity_id"])
        self.assertEqual(named["Orion"]["ownership"], "AMBIGUOUS")
        self.assertEqual(named["The dataset"]["identity_rule"], "ENT_LOCAL_NOMINAL")
        self.assertEqual(result, self.register(text))

    def test_external_component_and_conflicting_ownership(self):
        result = self.register("Methods\nOur method uses the external BERT encoder as a component. "
                               "We introduce the Atlas dataset. We later describe the external Atlas dataset.")
        entities = {entry["canonical_name"]: entry for entry in result["entities"]}
        self.assertEqual(entities["BERT"]["ownership"], "OTHER_WORK")
        self.assertIn("COMPONENT", entities["BERT"]["roles"])
        self.assertEqual(entities["Atlas"]["ownership"], "AMBIGUOUS")
        self.assertTrue(entities["Atlas"]["ownership_conflict"])

    def test_nominal_types_and_separate_locators(self):
        result = self.register("Results\nOur study reports a new result. "
                               "Our experiment evaluates a classification task. "
                               "Our method uses a model and a dataset.")
        self.assertEqual({entry["type"] for entry in result["entities"]},
                         {"STUDY", "RESULT", "EXPERIMENT", "TASK", "METHOD", "MODEL", "DATASET"})

    def test_cross_page_and_bibliography(self):
        result = self.register("Results\nWe evaluate on the external Atlas",
                               "dataset.\nReferences\nThe Hidden dataset is described here.")
        atlas, = result["entities"]
        self.assertEqual(atlas["canonical_name"], "Atlas")
        self.assertEqual(len(atlas["mentions"][0]["spans"]), 2)

    def test_ambiguous_bare_name_and_non_pronominal_only(self):
        result = self.register("Results\nWe use the Helix model. We also evaluate on the Helix dataset. "
                               "Helix is popular. It produces good results.")
        helix = [entity for entity in result["entities"] if entity["canonical_name"] == "Helix"]
        self.assertEqual({entity["type"] for entity in helix}, {"DATASET", "MODEL"})
        self.assertTrue(all(len(entity["mentions"]) == 1 for entity in helix))

    def test_acronym_and_citation_are_not_merged_as_names(self):
        result = self.register("Methods\nThe AL method samples new examples. "
                               "Smith et al. (2022) report similar numbers. "
                               "The LoRA (Hu et al., 2022) technique is efficient.")
        names = {entity["canonical_name"] for entity in result["entities"]}
        self.assertIn("AL", names)
        self.assertIn("LoRA", names)
        self.assertNotIn("al", names)
        self.assertNotIn("LoRA Hu", names)


if __name__ == "__main__":
    unittest.main()
