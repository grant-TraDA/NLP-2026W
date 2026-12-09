from unittest.mock import patch

import numpy as np
import pytest

from .evaluate import (
    Corpus,
    chunks_to_titles,
    load_corpus_and_embeds,
    retrieve,
    run,
    score,
)


def test_retrieve():
    query_embeddings = np.array([[1.0, 0.0]])
    chunk_embeddings = np.array(
        [
            [0.1, 0.9],
            [0.9, 0.1],
            [1.0, 0.0],
        ]
    )

    result = retrieve(
        query_idx=0,
        n=2,
        chunk_embeddings=chunk_embeddings,
        query_embeddings=query_embeddings,
    )
    assert result == [2, 1]


def test_chunks_to_titles():
    titles = ["Dokument A", "Dokument B", "Dokument A", "Dokument C", "Dokument D"]
    chunk_idxs = [0, 2, 1, 3]
    result = chunks_to_titles(chunk_idxs, titles, k=2)
    assert result == ["Dokument A", "Dokument B"]

    result2 = chunks_to_titles(chunk_idxs, titles, k=10)
    assert result2 == ["Dokument A", "Dokument B", "Dokument C"]


def test_score_basic():
    gt = ["Doc1", "Doc2"]
    retrieved = ["Doc3", "Doc1", "Doc4"]

    metrics = score(retrieved, gt)

    assert metrics.recall_at_k == 0.5
    assert metrics.all_gold_at_k == 0.0
    assert metrics.hit_at_k == 1.0
    assert metrics.rr == 0.5


def test_score_perfect():
    gt = ["Doc1", "Doc2"]
    retrieved = ["Doc1", "Doc2"]

    metrics = score(retrieved, gt)

    assert metrics.recall_at_k == 1.0
    assert metrics.all_gold_at_k == 1.0
    assert metrics.hit_at_k == 1.0
    assert metrics.rr == 1.0


def test_score_empty_gt():
    gt = []
    retrieved = ["Doc1"]

    metrics = score(retrieved, gt)

    assert metrics.recall_at_k == 0.0
    assert metrics.all_gold_at_k == 0.0
    assert metrics.hit_at_k == 0.0
    assert metrics.rr == 0.0


@patch("src.rag_frameworks_comparison.evaluate.Path.read_text")
@patch("src.rag_frameworks_comparison.evaluate.np.load")
def test_load_corpus_and_embeds(mock_np_load, mock_read_text):
    mock_read_text.side_effect = [
        '[{"title": "Title 1"}, {"title": "Title 2"}]',
        '{"q1": {"supporting_titles": ["Title 1"]}}',
    ]

    mock_chunk_embeds = np.zeros((2, 128))
    mock_query_embeds = np.zeros((1, 128))
    mock_np_load.side_effect = [mock_chunk_embeds, mock_query_embeds]

    corpus, embeddings = load_corpus_and_embeds()

    assert len(corpus.chunks) == 2
    assert len(corpus.ground_truth) == 1
    assert corpus.titles == ["Title 1", "Title 2"]
    assert embeddings.chunk_embeds.shape == (2, 128)
    assert embeddings.query_embeds.shape == (1, 128)


@patch("src.rag_frameworks_comparison.evaluate.Path.read_text")
@patch("src.rag_frameworks_comparison.evaluate.np.load")
def test_load_corpus_and_embeds_raises_value_error(mock_np_load, mock_read_text):
    mock_read_text.side_effect = ['[{"title": "Title 1"}]', '{"q1": {}}']

    mock_np_load.side_effect = [np.zeros((5, 128)), np.zeros((1, 128))]

    with pytest.raises(ValueError, match="Embeddings shape does not match"):
        load_corpus_and_embeds()


@patch("src.rag_frameworks_comparison.evaluate.np.save")
@patch("src.rag_frameworks_comparison.evaluate.Path.mkdir")
def test_run(mock_mkdir, mock_save):
    corpus = Corpus(
        chunks=[{"title": "A"}, {"title": "B"}],
        ground_truth={"q1": {"supporting_titles": ["B"]}},
        titles=["A", "B"],
    )

    def mock_retrieve_func(query_idx, n):
        return [1, 0]

    res = run(
        retrieve_func=mock_retrieve_func,
        framework_name="test_framework",
        corpus=corpus,
        k=1,
        n_chunks=2,
    )

    mock_mkdir.assert_called_once_with(exist_ok=True)

    assert len(res) == 1

    np.testing.assert_array_equal(res[0], np.array([1.0, 1.0, 1.0, 1.0]))
