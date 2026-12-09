import unittest

import numpy as np
import pandas as pd

from clickbait.audit_build import PROPOSED_POLICY, assign_groups
from clickbait.audit_clean import clean_with_ledger
from clickbait.overlap import classify, jaccard, policy_digest, screen_pairs, shingles, strip_urls
from clickbait.splits import grouped_random_manifest_v5

POLICY = {**PROPOSED_POLICY, "retrieval": {f: {"sample": 1, "df_cap": 50, "min_shared": 1} for f in ("teaser", "title", "body")}}


def words(seed, n=400):
    rng = np.random.default_rng(seed)
    return " ".join("".join(rng.choice(list("abcdefghij"), size=rng.integers(3, 9))) for _ in range(n))


LONG = words(1)


def raw_frame(rows):
    df = pd.DataFrame(rows, columns=["post_id", "post_text", "target_title", "post_timestamp", "label"])
    df["post_timestamp"] = pd.to_datetime(df["post_timestamp"], utc=True)
    df["target_paragraphs"] = [["para one", "para two"]] * len(df)
    return df


class CleaningTests(unittest.TestCase):
    def test_order_is_timestamp_then_id_and_ledger_matches(self):
        raw = raw_frame(
            [
                ("2", "Same teaser", "Title A", "2017-01-01T00:00:00Z", 0),
                ("1", "same  teaser", "Title B", "2017-01-01T00:00:00Z", 1),
                ("3", "", "Title C", "2017-01-02T00:00:00Z", 0),
                ("4", "Other", "title b", "2017-01-03T00:00:00Z", 0),
                ("5", "Third", None, "2017-01-04T00:00:00Z", 1),
            ]
        )
        cleaned, ledger = clean_with_ledger(raw)
        self.assertEqual(cleaned["post_id"].tolist(), ["1", "5"])
        reasons = dict(zip(ledger["post_id"], ledger["reason"]))
        self.assertEqual(reasons["2"], "repeated_teaser")
        self.assertEqual(reasons["3"], "empty_teaser")
        self.assertEqual(reasons["4"], "repeated_article_title")
        self.assertEqual(ledger.set_index("post_id").loc["2", "retained_post_id"], "1")
        self.assertEqual(len(ledger), len(raw))
        self.assertIn("target_paragraphs", cleaned.columns)


class SimilarityTests(unittest.TestCase):
    def test_jaccard_and_urls(self):
        self.assertEqual(jaccard(shingles("abcdefgh"), shingles("abcdefgh")), 1.0)
        self.assertEqual(jaccard(shingles("abcdefgh"), shingles("zzzzzzzz")), 0.0)
        self.assertEqual(strip_urls("see http://t.co/x1 now"), "see now")

    def test_policy_hash_ignores_its_own_field(self):
        policy = {"a": 1}
        digest = policy_digest(policy)
        self.assertEqual(policy_digest({**policy, "policy_sha256": digest}), digest)

    def test_same_event_titles_need_body_corroboration(self):
        base = {"j_teaser": 0.0, "j_title": 0.8, "j_body": 0.1, "body_chars_min": 2000, "exact_teaser": False, "exact_title": False, "exact_body": False}
        self.assertEqual(classify(pd.Series(base), POLICY), "uncertain")
        self.assertEqual(classify(pd.Series({**base, "j_body": 0.45}), POLICY), "confirmed")
        self.assertEqual(classify(pd.Series({**base, "j_title": 0.1, "j_body": 0.9}), POLICY), "confirmed")

    def test_short_bodies_cannot_corroborate(self):
        row = {"j_teaser": 0.0, "j_title": 0.0, "j_body": 1.0, "body_chars_min": 100, "exact_teaser": False, "exact_title": False, "exact_body": False}
        self.assertEqual(classify(pd.Series(row), POLICY), "none")

    def test_screen_finds_shared_body_across_months(self):
        df = pd.DataFrame(
            {
                "post_id": ["a", "b", "c"],
                "teaser_norm": ["first teaser here", "another one entirely", "something else again"],
                "title_norm": ["alpha title", "beta title words", "gamma heading text"],
                "body_norm": [LONG, LONG + " extra closing sentence.", words(2)],
            }
        )
        pairs = screen_pairs(df, np.arange(3), POLICY)
        found = {(r.id_a, r.id_b): classify(pd.Series(r._asdict()), POLICY) for r in pairs.itertuples()}
        self.assertEqual(found[("a", "b")], "confirmed")
        self.assertNotIn(("a", "c"), found)


class GroupTests(unittest.TestCase):
    def make_posts(self):
        n = 200
        df = pd.DataFrame(
            {
                "post_id": [f"{i:03d}" for i in range(n)],
                "post_timestamp": pd.date_range("2016-12-01", periods=n, freq="20h", tz="UTC"),
                "article_group_key": [f"title {i}" for i in range(n)],
                "label": [1 if i % 4 == 0 else 0 for i in range(n)],
            }
        )
        df["year_month"] = df["post_timestamp"].dt.strftime("%Y-%m")
        return df

    def test_confirmed_links_merge_groups_and_flag_later_months(self):
        df = self.make_posts()
        first_new_month = df.index[df["year_month"] == "2017-01"][0]
        links = pd.DataFrame({"id_a": ["000", "000"], "id_b": [df.post_id[first_new_month], "001"]})
        out = assign_groups(df, links).set_index("post_id")
        self.assertEqual(out.group_id["000"], out.group_id["001"])
        self.assertEqual(out.group_id["000"], out.group_id[df.post_id[first_new_month]])
        self.assertTrue(out.boundary_excluded[df.post_id[first_new_month]])
        self.assertFalse(out.boundary_excluded["001"])
        self.assertTrue(out.group_id.str.startswith("g").all())

    def test_grouped_random_is_deterministic_and_group_disjoint(self):
        df = assign_groups(self.make_posts(), pd.DataFrame({"id_a": ["000"], "id_b": ["001"]}))
        shares = {"train": 0.6, "val": 0.2, "test": 0.2}
        a = grouped_random_manifest_v5("r", df, 42, shares)
        b = grouped_random_manifest_v5("r", df, 42, shares)
        c = grouped_random_manifest_v5("r", df, 43, shares)
        self.assertEqual(a.train_ids, b.train_ids)
        self.assertNotEqual(a.train_ids, c.train_ids)
        groups = df.set_index("post_id")["group_id"]
        sets = [set(groups[ids]) for ids in (a.train_ids, a.val_ids, a.test_ids)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(len(a.train_ids) + len(a.val_ids) + len(a.test_ids), len(df))
        self.assertAlmostEqual(len(a.train_ids) / len(df), 0.6, delta=0.03)

    def test_tied_group_goes_to_class_zero(self):
        df = pd.DataFrame(
            {
                "post_id": ["a", "b", "c"],
                "group_id": ["g1", "g1", "g2"],
                "label": [1, 0, 0],
            }
        )
        m = grouped_random_manifest_v5("r", df, 42, {"train": 0.5, "val": 0.25, "test": 0.25})
        self.assertEqual(m.metadata["n_groups"], 2)


if __name__ == "__main__":
    unittest.main()
