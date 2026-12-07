"""Offline pipeline: raw CSVs -> cleaned songs, content matrix, interaction matrix.

Usage::

    python -m recsys.pipeline --data-dir data --artifact-dir artifacts            # all stages
    python -m recsys.pipeline --stage features --data-dir data --artifact-dir artifacts
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from recsys import data, features
from recsys.config import Paths

logger = logging.getLogger("recsys.pipeline")
STAGES = ("clean", "features", "interactions")


def run_clean(paths: Paths) -> None:
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(paths.raw_songs)
    cleaned = data.clean_songs(raw)
    cleaned.to_csv(paths.cleaned_songs, index=False)
    logger.info("cleaned %d -> %d songs", len(raw), len(cleaned))


def run_features(paths: Paths) -> None:
    songs = pd.read_csv(paths.cleaned_songs)
    frame = data.feature_frame(songs)
    transformer = features.fit_transformer(frame)
    matrix = features.transform(transformer, frame)
    features.save_transformer(transformer, paths.transformer)
    save_npz(paths.content_matrix, matrix)
    logger.info("content matrix %s", matrix.shape)


def run_interactions(paths: Paths) -> None:
    matrix, track_ids = data.build_interaction_matrix(paths.raw_history)
    save_npz(paths.interaction_matrix, matrix)
    np.save(paths.track_ids, track_ids, allow_pickle=False)
    logger.info("interaction matrix %s (nnz=%d)", matrix.shape, matrix.nnz)


def write_metadata(paths: Paths) -> None:
    songs = pd.read_csv(paths.cleaned_songs, usecols=["track_id"])
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": paths.synthetic_marker.exists(),
        "n_tracks": int(len(songs)),
    }
    paths.metadata.write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--artifact-dir", default=None)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    env = Paths.from_env()
    paths = Paths(
        data_dir=Path(args.data_dir) if args.data_dir else env.data_dir,
        artifact_dir=Path(args.artifact_dir) if args.artifact_dir else env.artifact_dir,
    )
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)

    stages = STAGES if args.stage == "all" else (args.stage,)
    runners = {"clean": run_clean, "features": run_features, "interactions": run_interactions}
    for stage in stages:
        logger.info("stage: %s", stage)
        runners[stage](paths)
    if paths.cleaned_songs.exists():
        write_metadata(paths)


if __name__ == "__main__":
    main()
