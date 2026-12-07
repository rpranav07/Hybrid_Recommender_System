"""Data cleaning and construction of the track x user interaction matrix."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys.config import NON_FEATURE_COLS

logger = logging.getLogger(__name__)


def clean_songs(data: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate on ``track_id``, drop unused columns and normalise text.

    Text columns (name, artist, tags) are lower-cased so that matching is
    case-insensitive; the UI title-cases them for display.
    """
    cleaned = (
        data.drop_duplicates(subset="track_id")
        .drop(columns=["genre", "spotify_id"], errors="ignore")
        .fillna({"tags": "no_tags"})
        .reset_index(drop=True)
    )
    for column in ("name", "artist", "tags"):
        cleaned[column] = cleaned[column].astype(str).str.lower()
    return cleaned


def feature_frame(songs: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns used for content-based similarity."""
    return songs.drop(columns=NON_FEATURE_COLS, errors="ignore")


def build_interaction_matrix(
    history_csv: str | Path, chunksize: int = 2_000_000
) -> tuple[csr_matrix, np.ndarray]:
    """Build a (tracks x users) playcount matrix from a listening-history CSV.

    The file is streamed in chunks and partially aggregated, so peak memory stays
    well below the size of the raw 600 MB history. Tracks are sorted
    lexicographically, matching the ordering of the original Dask pipeline.

    Returns:
        matrix: sparse CSR matrix of summed playcounts (float32).
        track_ids: array of track-id strings; ``track_ids[i]`` is row ``i``.
    """
    parts = []
    reader = pd.read_csv(
        history_csv, usecols=["user_id", "track_id", "playcount"], chunksize=chunksize
    )
    for i, chunk in enumerate(reader):
        logger.info("aggregating history chunk %d (%d rows)", i, len(chunk))
        parts.append(
            chunk.groupby(["track_id", "user_id"], sort=False, as_index=False)["playcount"].sum()
        )
    if not parts:
        raise ValueError(f"No rows found in {history_csv}")

    merged = pd.concat(parts, ignore_index=True)
    merged = merged.groupby(["track_id", "user_id"], sort=False, as_index=False)["playcount"].sum()

    track_codes, track_index = pd.factorize(merged["track_id"], sort=True)
    user_codes, user_index = pd.factorize(merged["user_id"], sort=True)

    matrix = csr_matrix(
        (merged["playcount"].to_numpy(dtype=np.float32), (track_codes, user_codes)),
        shape=(len(track_index), len(user_index)),
    )
    return matrix, np.asarray(track_index, dtype=str)
