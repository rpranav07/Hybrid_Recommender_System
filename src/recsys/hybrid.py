"""Hybrid content + collaborative recommender.

Design notes
------------
* **Content similarity** is cosine similarity between engineered audio/metadata vectors
  and is available for *every* track in the catalogue.
* **Collaborative similarity** is item-item cosine similarity of playcount vectors and is
  only available for tracks that appear in the listening history.
* The two signals are min-max normalised per query and blended with a weight. Tracks
  without listening data fall back to content-only recommendations (cold start).
* Rows of the content matrix and rows of the interaction matrix are aligned through
  ``track_id`` lookups, *not* by assuming identical ordering. The original implementation
  silently relied on that assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from recsys.config import FINGERPRINT_COLS

DISPLAY_COLUMNS = ["track_id", "name", "artist", "year", "spotify_preview_url", *FINGERPRINT_COLS]


def minmax(scores: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant vector maps to zeros instead of NaN."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores
    low, high = scores.min(), scores.max()
    if high - low < 1e-12:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


@dataclass(frozen=True)
class Components:
    """Raw per-candidate similarity signals for one seed track."""

    seed_pos: int
    candidates: np.ndarray  # positions into ``songs``
    content: np.ndarray  # cosine similarity, aligned with ``candidates``
    collaborative: np.ndarray | None  # None => no listening data for the seed


@dataclass(frozen=True)
class Recommendation:
    """Result of a recommendation query."""

    seed: pd.Series
    items: pd.DataFrame
    strategy: str  # "hybrid" | "content"
    collaborative_weight: float
    notes: list[str] = field(default_factory=list)


class HybridRecommender:
    """Serve content-based and hybrid recommendations from precomputed matrices."""

    def __init__(
        self,
        songs: pd.DataFrame,
        content_matrix: csr_matrix,
        interaction_matrix: csr_matrix,
        track_ids: np.ndarray,
    ) -> None:
        if content_matrix.shape[0] != len(songs):
            raise ValueError(
                f"content matrix has {content_matrix.shape[0]} rows but the catalogue has "
                f"{len(songs)} songs; regenerate artifacts with `make pipeline`."
            )
        if interaction_matrix.shape[0] != len(track_ids):
            raise ValueError(
                f"interaction matrix has {interaction_matrix.shape[0]} rows but there are "
                f"{len(track_ids)} track ids."
            )

        self.songs = songs.reset_index(drop=True)
        self.content_matrix = content_matrix.tocsr()
        self.raw_interactions = interaction_matrix.tocsr()
        self._content = normalize(self.content_matrix)
        self._interactions = normalize(interaction_matrix.tocsr())
        self.track_ids = np.asarray(track_ids).astype(str)

        # catalogue position <-> interaction-matrix row (or -1 when never listened to)
        self._interaction_row = pd.Index(self.track_ids).get_indexer(self.songs["track_id"])
        self._position = pd.Series(np.arange(len(self.songs)), index=self.songs["track_id"])
        self._search_text = (self.songs["name"] + " " + self.songs["artist"]).to_numpy(dtype=str)

        listeners = np.asarray((interaction_matrix > 0).sum(axis=1)).ravel()
        self._listeners = np.zeros(len(self.songs), dtype=np.int64)
        has_row = self._interaction_row >= 0
        self._listeners[has_row] = listeners[self._interaction_row[has_row]]

    # ------------------------------------------------------------------ catalogue
    @property
    def n_tracks(self) -> int:
        return len(self.songs)

    @property
    def n_tracks_with_listening_data(self) -> int:
        return int((self._interaction_row >= 0).sum())

    @property
    def n_users(self) -> int:
        return int(self._interactions.shape[1])

    @property
    def n_interactions(self) -> int:
        return int(self._interactions.nnz)

    def has_listening_data(self, track_id: str) -> bool:
        return bool(self._interaction_row[self._position[track_id]] >= 0)

    def popular_tracks(self, n: int = 5) -> pd.DataFrame:
        order = np.argsort(-self._listeners, kind="stable")[:n]
        return self.songs.iloc[order][["track_id", "name", "artist"]]

    def search(self, query: str, limit: int = 25) -> pd.DataFrame:
        """Case-insensitive search over ``name + artist``; every token must match."""
        tokens = query.lower().split()
        if not tokens:
            return self.songs.iloc[0:0][["track_id", "name", "artist"]]
        mask = np.ones(len(self.songs), dtype=bool)
        for token in tokens:
            mask &= np.char.find(self._search_text, token) >= 0
        hits = np.flatnonzero(mask)
        if hits.size == 0:
            return self.songs.iloc[0:0][["track_id", "name", "artist"]]
        names = self.songs["name"].to_numpy()[hits]
        starts = np.fromiter((n.startswith(tokens[0]) for n in names), dtype=bool, count=len(hits))
        # best first: name starts with query, then most-listened
        order = np.lexsort((-self._listeners[hits], ~starts))[:limit]
        return self.songs.iloc[hits[order]][["track_id", "name", "artist"]]

    def find(self, name: str, artist: str) -> str | None:
        """Exact (case-insensitive) lookup, mirroring the original app's behaviour."""
        match = self.songs[
            (self.songs["name"] == name.lower()) & (self.songs["artist"] == artist.lower())
        ]
        return None if match.empty else str(match.iloc[0]["track_id"])

    def intra_list_diversity(self, positions: np.ndarray) -> float:
        """1 - mean pairwise content cosine among the given catalogue positions."""
        n = len(positions)
        if n < 2:
            return 0.0
        block = self._content[positions]
        sims = (block @ block.T).toarray()
        mean_off_diagonal = (sims.sum() - np.trace(sims)) / (n * (n - 1))
        return float(1.0 - mean_off_diagonal)

    # ------------------------------------------------------------------ scoring
    def components(self, track_id: str) -> Components:
        """Compute raw content and collaborative similarities for a seed track."""
        if track_id not in self._position.index:
            raise KeyError(f"Unknown track_id: {track_id!r}")
        seed_pos = int(self._position[track_id])

        content_all = (self._content @ self._content[seed_pos].T).toarray().ravel()

        seed_row = int(self._interaction_row[seed_pos])
        if seed_row < 0:
            candidates = np.arange(len(self.songs))
            return Components(seed_pos, candidates, content_all, None)

        candidates = np.flatnonzero(self._interaction_row >= 0)
        collab_all = (self._interactions @ self._interactions[seed_row].T).toarray().ravel()
        return Components(
            seed_pos,
            candidates,
            content_all[candidates],
            collab_all[self._interaction_row[candidates]],
        )

    @staticmethod
    def blend(components: Components, collaborative_weight: float) -> np.ndarray:
        """Weighted sum of per-query-normalised signals (content-only when no CF signal)."""
        if components.collaborative is None or collaborative_weight <= 0:
            return minmax(components.content)
        w = collaborative_weight
        return (1 - w) * minmax(components.content) + w * minmax(components.collaborative)

    def rank(self, components: Components, collaborative_weight: float, k: int) -> np.ndarray:
        """Return the catalogue positions of the top-``k`` candidates (seed excluded)."""
        scores = self.blend(components, collaborative_weight).copy()
        scores[components.candidates == components.seed_pos] = -np.inf
        k = min(k, len(scores) - 1)
        if k <= 0:
            return components.candidates[:0]
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return components.candidates[top]

    # ------------------------------------------------------------------ public API
    def recommend(
        self, track_id: str, k: int = 10, collaborative_weight: float = 0.5
    ) -> Recommendation:
        """Recommend ``k`` tracks similar to ``track_id``.

        Args:
            track_id: seed track.
            k: number of recommendations (the seed itself is never returned).
            collaborative_weight: share of the blend taken by listener behaviour, in [0, 1].
                Ignored (content-only) when the seed has no listening data.
        """
        if not 0.0 <= collaborative_weight <= 1.0:
            raise ValueError("collaborative_weight must be within [0, 1]")
        if k < 1:
            raise ValueError("k must be >= 1")

        comp = self.components(track_id)
        top = self.rank(comp, collaborative_weight, k)

        # per-candidate signal lookup
        where = {int(pos): i for i, pos in enumerate(comp.candidates)}
        idx = np.array([where[int(p)] for p in top])
        combined = self.blend(comp, collaborative_weight)[idx]

        items = self.songs.iloc[top][DISPLAY_COLUMNS].reset_index(drop=True)
        items["score"] = combined
        items["content_score"] = np.clip(comp.content[idx], 0, 1)
        items["collaborative_score"] = (
            np.clip(comp.collaborative[idx], 0, 1) if comp.collaborative is not None else np.nan
        )

        hybrid = comp.collaborative is not None and collaborative_weight > 0
        notes = []
        if comp.collaborative is None:
            notes.append(
                "No listening data for this track, so only sound/metadata similarity is used."
            )
        return Recommendation(
            seed=self.songs.iloc[comp.seed_pos][DISPLAY_COLUMNS],
            items=items,
            strategy="hybrid" if hybrid else "content",
            collaborative_weight=collaborative_weight if hybrid else 0.0,
            notes=notes,
        )
