import numpy as np
import pytest

from recsys import evaluation as ev


def test_ranking_metrics_known_values():
    ranked = np.array([5, 1, 9, 2])
    relevant = {1, 2, 7}
    assert ev.precision_at_k(ranked, relevant, 4) == pytest.approx(0.5)
    assert ev.recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert ev.hit_at_k(ranked, relevant, 1) == 0.0
    assert ev.hit_at_k(ranked, relevant, 2) == 1.0
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert ev.ndcg_at_k(ranked, relevant, 4) == pytest.approx(dcg / idcg)


def test_perfect_ranking_has_ndcg_one():
    assert ev.ndcg_at_k(np.array([3, 4]), {3, 4}, 2) == pytest.approx(1.0)


def test_evaluate_runs_and_collaborative_signal_beats_popularity_on_structured_data(recommender):
    table = ev.evaluate(recommender, k=10, max_cases=150, seed=1)
    assert {"popularity", "content_only", "collaborative_only", "hybrid_w0.5"} <= set(table.index)
    assert table["n_cases"].min() > 20
    # The synthetic data has real taste clusters, so behaviour-based signals must beat a
    # non-personalised baseline. (Says nothing about real-world quality; it guards the plumbing.)
    assert table.loc["collaborative_only", "ndcg@10"] > table.loc["popularity", "ndcg@10"]
    assert (table["coverage"].between(0, 1)).all()


def test_markdown_table(recommender):
    table = ev.evaluate(recommender, k=5, max_cases=30, seed=2)
    markdown = ev.to_markdown(table)
    assert markdown.startswith("| strategy |") and "popularity" in markdown
