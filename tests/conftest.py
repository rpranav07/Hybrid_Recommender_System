from __future__ import annotations

import pytest

from recsys import pipeline
from recsys.artifacts import load_recommender
from recsys.config import Paths
from recsys.sample_data import generate_sample_dataset


@pytest.fixture(scope="session")
def paths(tmp_path_factory) -> Paths:
    root = tmp_path_factory.mktemp("recsys")
    data_dir, artifact_dir = root / "data", root / "artifacts"
    generate_sample_dataset(data_dir, n_tracks=600, n_users=500, seed=3)
    pipeline.main(["--data-dir", str(data_dir), "--artifact-dir", str(artifact_dir)])
    return Paths(data_dir=data_dir, artifact_dir=artifact_dir)


@pytest.fixture(scope="session")
def recommender(paths):
    return load_recommender(paths)
