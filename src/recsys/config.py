"""Central configuration: feature definitions and filesystem layout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --- Content-feature definitions (identical to the original notebook design) ---
FREQUENCY_ENCODE_COLS = ["year"]
ONE_HOT_COLS = ["artist", "time_signature", "key"]
TFIDF_COL = "tags"
TFIDF_MAX_FEATURES = 85
STANDARD_SCALE_COLS = ["duration_ms", "loudness", "tempo"]
MIN_MAX_SCALE_COLS = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]
PASSTHROUGH_COLS = ["mode"]

# Columns that identify a track but carry no musical signal.
NON_FEATURE_COLS = ["track_id", "name", "spotify_preview_url"]

# Audio features shown in the UI "sound fingerprint" (all already in [0, 1]).
FINGERPRINT_COLS = MIN_MAX_SCALE_COLS


@dataclass(frozen=True)
class Paths:
    """Where raw data and generated artifacts live."""

    data_dir: Path
    artifact_dir: Path

    @property
    def raw_songs(self) -> Path:
        return self.data_dir / "Music Info.csv"

    @property
    def raw_history(self) -> Path:
        return self.data_dir / "User Listening History.csv"

    @property
    def synthetic_marker(self) -> Path:
        return self.data_dir / "SYNTHETIC"

    @property
    def cleaned_songs(self) -> Path:
        return self.artifact_dir / "cleaned_data.csv"

    @property
    def content_matrix(self) -> Path:
        return self.artifact_dir / "transformed_data.npz"

    @property
    def transformer(self) -> Path:
        return self.artifact_dir / "transformer.joblib"

    @property
    def interaction_matrix(self) -> Path:
        return self.artifact_dir / "interaction_matrix.npz"

    @property
    def track_ids(self) -> Path:
        return self.artifact_dir / "track_ids.npy"

    @property
    def metadata(self) -> Path:
        return self.artifact_dir / "metadata.json"

    @classmethod
    def from_env(cls) -> Paths:
        """Resolve paths from RECSYS_DATA_DIR / RECSYS_ARTIFACT_DIR (with sane defaults)."""
        data_dir = Path(os.environ.get("RECSYS_DATA_DIR", "data"))
        artifact_dir = Path(os.environ.get("RECSYS_ARTIFACT_DIR", "artifacts"))
        return cls(data_dir=data_dir, artifact_dir=artifact_dir)
