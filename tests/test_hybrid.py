import numpy as np
import pandas as pd
import pytest
from scipy.sparse import load_npz

from recsys.hybrid import HybridRecommender, minmax


def test_minmax_constant_vector_is_zero_not_nan():
    # regression: the original implementation divided by zero here
    np.testing.assert_array_equal(minmax(np.array([0.3, 0.3, 0.3])), [0, 0, 0])
    np.testing.assert_allclose(minmax(np.array([1.0, 2.0, 3.0])), [0, 0.5, 1])


def test_seed_is_never_recommended_and_k_is_respected(recommender):
    track = recommender.popular_tracks(1).iloc[0]["track_id"]
    for k in (1, 5, 20):
        rec = recommender.recommend(track, k=k)
        assert len(rec.items) == k
        assert track not in set(rec.items["track_id"])
        assert rec.items["track_id"].is_unique


def test_scores_are_sorted_and_bounded(recommender):
    track = recommender.popular_tracks(1).iloc[0]["track_id"]
    items = recommender.recommend(track, k=10, collaborative_weight=0.5).items
    assert items["score"].is_monotonic_decreasing
    assert items["score"].between(0, 1).all()


def test_cold_start_falls_back_to_content(recommender):
    cold = [t for t in recommender.songs["track_id"] if not recommender.has_listening_data(t)]
    assert cold, "sample data should contain tracks without listening data"
    rec = recommender.recommend(cold[0], k=5, collaborative_weight=0.9)
    assert rec.strategy == "content"
    assert rec.collaborative_weight == 0.0
    assert rec.items["collaborative_score"].isna().all()
    assert rec.notes


def test_weight_zero_equals_content_ranking_and_weight_changes_hybrid(recommender):
    track = recommender.popular_tracks(1).iloc[0]["track_id"]
    content = recommender.recommend(track, k=10, collaborative_weight=0.0)
    hybrid = recommender.recommend(track, k=10, collaborative_weight=0.7)
    assert content.strategy == "content" and hybrid.strategy == "hybrid"
    assert list(content.items["track_id"]) != list(hybrid.items["track_id"])


def test_invalid_arguments(recommender):
    track = recommender.songs["track_id"].iloc[0]
    with pytest.raises(ValueError):
        recommender.recommend(track, collaborative_weight=1.5)
    with pytest.raises(ValueError):
        recommender.recommend(track, k=0)
    with pytest.raises(KeyError):
        recommender.recommend("does-not-exist")


def test_results_do_not_depend_on_interaction_matrix_row_order(paths, recommender):
    """Alignment is by track_id, not by position (the original code assumed matching order)."""
    matrix = load_npz(paths.interaction_matrix)
    ids = np.load(paths.track_ids)
    perm = np.random.default_rng(0).permutation(len(ids))
    shuffled = HybridRecommender(
        pd.read_csv(paths.cleaned_songs), load_npz(paths.content_matrix), matrix[perm], ids[perm]
    )
    track = recommender.popular_tracks(1).iloc[0]["track_id"]
    a = recommender.recommend(track, k=10, collaborative_weight=0.5).items
    b = shuffled.recommend(track, k=10, collaborative_weight=0.5).items
    assert list(a["track_id"]) == list(b["track_id"])
    np.testing.assert_allclose(a["score"], b["score"])


def test_constructor_rejects_mismatched_artifacts(paths):
    matrix = load_npz(paths.content_matrix)
    songs = pd.read_csv(paths.cleaned_songs).iloc[:-1]
    with pytest.raises(ValueError, match="regenerate artifacts"):
        HybridRecommender(
            songs, matrix, load_npz(paths.interaction_matrix), np.load(paths.track_ids)
        )


def test_search(recommender):
    row = recommender.songs.iloc[10]
    hits = recommender.search(f"{row['name']} {row['artist']}".upper())
    assert row["track_id"] in set(hits["track_id"])
    assert recommender.search("   ").empty
    assert recommender.search("zzzz-no-such-track").empty
    assert recommender.find(row["name"].title(), row["artist"].upper()) is not None
    assert recommender.find("nope", "nobody") is None
