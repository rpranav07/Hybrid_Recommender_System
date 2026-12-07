"""Load generated artifacts into a ready-to-serve :class:`HybridRecommender`."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from recsys.config import Paths
from recsys.hybrid import HybridRecommender

logger = logging.getLogger(__name__)


class ArtifactsNotFoundError(FileNotFoundError):
    """Raised when the pipeline has not been run yet."""


def _load_track_ids(path) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except ValueError:
        # Artifacts produced by the legacy pipeline stored an object array (pickled).
        logger.warning("%s is a legacy pickled array; regenerate with `make pipeline`.", path)
        return np.load(path, allow_pickle=True).astype(str)


def load_metadata(paths: Paths) -> dict:
    if paths.metadata.exists():
        return json.loads(paths.metadata.read_text())
    return {}


def load_recommender(paths: Paths | None = None) -> HybridRecommender:
    paths = paths or Paths.from_env()
    required = [
        paths.cleaned_songs,
        paths.content_matrix,
        paths.interaction_matrix,
        paths.track_ids,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise ArtifactsNotFoundError(
            "Missing artifacts: " + ", ".join(missing) + ". "
            "Run `make demo` for the bundled sample data or `make pipeline` for the full dataset."
        )
    songs = pd.read_csv(paths.cleaned_songs)
    return HybridRecommender(
        songs=songs,
        content_matrix=load_npz(paths.content_matrix),
        interaction_matrix=load_npz(paths.interaction_matrix),
        track_ids=_load_track_ids(paths.track_ids),
    )
