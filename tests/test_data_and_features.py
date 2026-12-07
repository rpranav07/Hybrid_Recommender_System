import numpy as np
import pandas as pd
import pytest

from recsys import data, features


def test_clean_songs_dedupes_lowercases_and_fills_tags():
    raw = pd.DataFrame(
        {
            "track_id": ["a", "a", "b"],
            "name": ["Song A", "Song A", "Song B"],
            "artist": ["The ARTIST", "The ARTIST", "Other"],
            "tags": ["Rock", "Rock", None],
            "genre": ["x", "x", "y"],
            "spotify_id": ["1", "1", "2"],
        }
    )
    cleaned = data.clean_songs(raw)
    assert list(cleaned["track_id"]) == ["a", "b"]
    assert list(cleaned["name"]) == ["song a", "song b"]
    assert list(cleaned["artist"]) == ["the artist", "other"]
    assert list(cleaned["tags"]) == ["rock", "no_tags"]
    assert "genre" not in cleaned and "spotify_id" not in cleaned


def test_interaction_matrix_sums_duplicates_and_sorts_tracks(tmp_path):
    csv = tmp_path / "history.csv"
    pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "track_id": ["t2", "t2", "t1", "t2"],
            "playcount": [1, 4, 3, 2],
        }
    ).to_csv(csv, index=False)
    matrix, track_ids = data.build_interaction_matrix(csv, chunksize=2)
    assert list(track_ids) == ["t1", "t2"]
    assert matrix.shape == (2, 2)
    assert matrix[1, 0] == 5  # t2 / u1: 1 + 4, summed across chunks
    assert matrix[0, 1] == 3


def test_frequency_encoder_maps_unseen_to_zero():
    enc = features.FrequencyEncoder().fit(pd.DataFrame({"year": [2000, 2000, 2010, 2010, 2010]}))
    out = enc.transform(pd.DataFrame({"year": [2000, 2010, 1999]}))
    np.testing.assert_allclose(out.ravel(), [0.4, 0.6, 0.0])


def test_fit_transformer_validates_columns():
    with pytest.raises(ValueError, match="missing required feature columns"):
        features.fit_transformer(pd.DataFrame({"year": [2000]}))


def test_content_matrix_is_sparse_with_one_row_per_song(paths):
    from scipy.sparse import issparse, load_npz

    matrix = load_npz(paths.content_matrix)
    songs = pd.read_csv(paths.cleaned_songs)
    assert issparse(matrix) and matrix.shape[0] == len(songs)
    assert np.isfinite(matrix.toarray()).all()


def test_track_ids_artifact_needs_no_pickle(paths):
    ids = np.load(paths.track_ids, allow_pickle=False)
    assert ids.dtype.kind == "U"
