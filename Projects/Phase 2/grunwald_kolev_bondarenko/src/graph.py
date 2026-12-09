"""Zero-LLM-token passage-entity graph, PPR retrieval, and edge perturbations.

Graph (LinearRAG-style, relation-free): a bipartite graph whose nodes are passages
and entities. An edge links a passage to every entity it mentions. Entities are
spaCy NER mentions plus Wikipedia titles found in the text (HotpotQA titles are
entity names, the analogue of hyperlinks).

Retrieval (HippoRAG-2-style): personalised PageRank (damping 0.5) seeded with
the entities found in the question, plus the dense top-20 passages with a small
weight 2.0 relative to the entity seeds (tuned on a disjoint split, see tune.py; HippoRAG 2 uses 0.05). Passages are ranked by
PPR mass. This is our re-implementation for the PoC, not the original code.

Perturbations act on the built graph (graph-level, after indexing):
  random   - remove p% of passage-entity edges uniformly at random
  targeted - remove p% of edges, first those that join a question's gold passage
             to a bridge entity (an entity linked to both gold passages)
  control  - remove p% of edges that touch no gold passage and no question
             entity (v1 negative control; invalid for PPR, see report)
  control_v2 - degree-matched control: like targeted, but the bridge edges are
             replaced by the same number of non-bridge gold-passage edges with
             the same entity-degree profile
"""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
import spacy

SKIP_LABELS = {"CARDINAL", "ORDINAL", "PERCENT", "QUANTITY", "MONEY", "TIME"}
_paren = re.compile(r"\s*\(.*?\)\s*$")


def norm_ent(s: str) -> str:
    s = _paren.sub("", s).lower().strip(" .,'\"")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return " ".join(s.split())


class EntityGraph:
    def __init__(self, corpus: list[dict], nlp_model: str = "en_core_web_sm"):
        self.nlp = spacy.load(nlp_model, disable=["lemmatizer"])
        self.corpus = corpus
        P = len(corpus)
        texts = [p["text"] for p in corpus]
        ents_per_p: list[set[str]] = []
        for doc in self.nlp.pipe(texts, batch_size=64):
            ents_per_p.append({norm_ent(e.text) for e in doc.ents
                               if e.label_ not in SKIP_LABELS and len(norm_ent(e.text)) > 1})
        # title entities: own title + titles mentioned in the text (word-boundary match)
        titles = {norm_ent(p["title"]) for p in corpus}
        titles = {t for t in titles if len(t) >= 4}
        low = [f" {re.sub(r'[^a-z0-9 ]', ' ', t.lower())} " for t in texts]
        for t in titles:
            pat = f" {re.sub(r'[^a-z0-9 ]', ' ', t)} "
            for i, lt in enumerate(low):
                if pat in lt:
                    ents_per_p[i].add(t)
        for i, p in enumerate(corpus):
            ents_per_p[i].add(norm_ent(p["title"]))

        self.ent2id: dict[str, int] = {}
        rows, cols = [], []
        for i, es in enumerate(ents_per_p):
            for e in sorted(es):  # sorted: edge order must not depend on hash randomisation
                j = self.ent2id.setdefault(e, len(self.ent2id))
                rows.append(i); cols.append(j)
        self.P, self.E = P, len(self.ent2id)
        self.edges = np.array(list(zip(rows, cols)), dtype=np.int64)  # (passage, entity)
        self.ents_per_p = ents_per_p
        self.active = np.ones(len(self.edges), dtype=bool)
        self._build_matrix()

    # ------------------------------------------------------------ structure
    def _build_matrix(self):
        e = self.edges[self.active]
        n = self.P + self.E
        r = np.concatenate([e[:, 0], self.P + e[:, 1]])
        c = np.concatenate([self.P + e[:, 1], e[:, 0]])
        A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        deg = np.asarray(A.sum(axis=0)).ravel()
        deg[deg == 0] = 1.0
        self.T = A @ sp.diags(1.0 / deg)  # column-stochastic transition

    def stats(self) -> dict:
        e = self.edges[self.active]
        pdeg = np.bincount(e[:, 0], minlength=self.P)
        edeg = np.bincount(e[:, 1], minlength=self.E)
        return {"passages": self.P, "entities": self.E, "edges": int(len(e)),
                "mean_entities_per_passage": round(float(pdeg.mean()), 2),
                "entities_in_>=2_passages": int((edeg >= 2).sum()),
                "isolated_passages": int((pdeg == 0).sum())}

    # ------------------------------------------------------------ retrieval
    def question_entities(self, q: str) -> list[int]:
        found = {norm_ent(e.text) for e in self.nlp(q).ents if e.label_ not in SKIP_LABELS}
        lq = f" {re.sub(r'[^a-z0-9 ]', ' ', q.lower())} "
        for name in self._long_names():
            if f" {name} " in lq:
                found.add(self._raw_name[name])
        return [self.ent2id[e] for e in found if e in self.ent2id]

    def _long_names(self):
        if not hasattr(self, "_raw_name"):
            self._raw_name = {re.sub(r"[^a-z0-9 ]", " ", e): e for e in self.ent2id if len(e) >= 4}
        return self._raw_name

    def search(self, q: str, k: int, dense_scores: np.ndarray | None = None,
               damping: float = 0.5, passage_weight: float = 2.0, k_dense: int = 20,
               iters: int = 50, specificity: bool = True) -> list[int]:
        n = self.P + self.E
        p0 = np.zeros(n)
        seeds = self.question_entities(q)
        if seeds:
            # HippoRAG node specificity: rarer entities get more seed mass (1 / #passages)
            edeg = np.bincount(self.edges[self.active][:, 1], minlength=self.E)
            w = np.array([1.0 / max(edeg[j], 1) if specificity else 1.0 for j in seeds])
            for j, wj in zip(seeds, w / w.sum()):
                p0[self.P + j] += wj
        if dense_scores is not None:
            top = np.argsort(-dense_scores)[:k_dense]
            w = np.clip(dense_scores[top], 0, None)
            if w.sum() > 0:
                # with no question entity, the dense seeds carry all the mass
                p0[top] += (passage_weight if seeds else 1.0) * w / w.sum()
        if p0.sum() == 0:
            return list(range(k))
        p0 /= p0.sum()
        x = p0.copy()
        for _ in range(iters):
            x = (1 - damping) * p0 + damping * (self.T @ x)
        return [int(i) for i in np.argsort(-x[: self.P])[:k]]

    # ------------------------------------------------------------ perturbation
    def reset(self):
        self.active[:] = True
        self._build_matrix()

    def bridge_edges(self, questions: list[dict], title2pid: dict[str, int]) -> np.ndarray:
        """Indices of edges joining a gold passage to an entity shared by both gold passages."""
        eidx = {(int(p), int(e)): i for i, (p, e) in enumerate(self.edges)}
        out = set()
        for q in questions:
            gp = [title2pid[t] for t in q["gold_titles"] if t in title2pid]
            if len(gp) < 2:
                continue
            shared = self.ents_per_p[gp[0]] & self.ents_per_p[gp[1]]
            for e in shared:
                j = self.ent2id[e]
                for p in gp:
                    if (p, j) in eidx:
                        out.add(eidx[(p, j)])
        return np.array(sorted(out), dtype=np.int64)

    def perturb(self, mode: str, frac: float, seed: int, questions=None, title2pid=None) -> dict:
        rng = np.random.default_rng(seed)
        m = len(self.edges)
        budget = int(round(frac * m))
        self.active[:] = True
        if mode == "random":
            drop = rng.choice(m, budget, replace=False)
            info = {}
        elif mode == "targeted":
            br = self.bridge_edges(questions, title2pid)
            br = rng.permutation(br)
            if len(br) >= budget:
                drop = br[:budget]
            else:
                rest = np.setdiff1d(np.arange(m), br)
                drop = np.concatenate([br, rng.choice(rest, budget - len(br), replace=False)])
            info = {"bridge_edges": int(len(br)), "bridge_edges_removed": int(min(len(br), budget))}
        elif mode == "control":
            gold = {title2pid[t] for q in questions for t in q["gold_titles"] if t in title2pid}
            qents = {j for q in questions for j in self.question_entities(q["question"])}
            ok = np.array([(p not in gold) and (e not in qents) for p, e in self.edges])
            pool = np.flatnonzero(ok)
            drop = rng.choice(pool, min(budget, len(pool)), replace=False)
            info = {"eligible_edges": int(len(pool))}
        elif mode == "control_v2":
            # Degree-matched control: same budget and same kind of random fill as "targeted",
            # but the bridge edges are swapped for an equal number of NON-bridge edges that also
            # touch a gold passage and whose entities have the same degree profile (log2 bins of
            # the entity's passage count). Edges to question entities are excluded, and bridge
            # edges are never removed. Only bridge-ness differs from "targeted".
            br = self.bridge_edges(questions, title2pid)
            is_br = np.zeros(m, dtype=bool)
            is_br[br] = True
            gold = {title2pid[t] for q in questions for t in q["gold_titles"] if t in title2pid}
            qents = {j for q in questions for j in self.question_entities(q["question"])}
            edeg = np.bincount(self.edges[:, 1], minlength=self.E)
            ebin = np.floor(np.log2(np.maximum(edeg, 1))).astype(int)[self.edges[:, 1]]
            ok = np.array([(p in gold) and (e not in qents) for p, e in self.edges]) & ~is_br
            pool = np.flatnonzero(ok)
            need = np.bincount(ebin[br], minlength=int(ebin.max()) + 1)
            parts, short = [], 0
            for b in np.flatnonzero(need):
                cand = pool[ebin[pool] == b]
                take = int(min(need[b], len(cand)))
                parts.append(rng.choice(cand, take, replace=False))
                short += int(need[b]) - take
            matched = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
            if short:  # bins with too few candidates: fill from the rest of the pool
                left = np.setdiff1d(pool, matched)
                matched = np.concatenate([matched, rng.choice(left, min(short, len(left)), replace=False)])
            n_core = min(len(matched), budget)
            core = rng.permutation(matched)[:n_core]
            rest = np.setdiff1d(np.arange(m), np.concatenate([br, core]))
            drop = np.concatenate([core, rng.choice(rest, budget - n_core, replace=False)])
            info = {"bridge_edges": int(len(br)), "matched_edges_removed": int(n_core),
                    "eligible_edges": int(len(pool)), "unmatched_filled": int(short)}
        else:
            raise ValueError(mode)
        self.active[drop] = False
        self._build_matrix()
        return {"mode": mode, "frac": frac, "seed": seed, "removed": int(len(drop)), "total": m, **info}
