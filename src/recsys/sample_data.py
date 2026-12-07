"""Generate a small *synthetic* dataset with the same schema as the real one.

Lets anyone run the app, tests and evaluation without downloading ~600 MB of data.
The songs, artists and listeners are fabricated: audio features and listening behaviour
are drawn from latent "taste clusters" so that content and collaborative signals are
both informative. It is a plumbing/sanity dataset, **not** a quality benchmark.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ADJECTIVES = [
    "Neon",
    "Velvet",
    "Paper",
    "Hollow",
    "Golden",
    "Midnight",
    "Static",
    "Quiet",
    "Electric",
    "Faded",
    "Silver",
    "Crimson",
    "Lunar",
    "Wild",
    "Slow",
    "Glass",
]
NOUNS = [
    "Harbor",
    "Echo",
    "Garden",
    "Signal",
    "Compass",
    "Parade",
    "Orbit",
    "River",
    "Lantern",
    "Mirage",
    "Engine",
    "Season",
    "Skyline",
    "Carousel",
    "Horizon",
    "Ember",
]
FIRST = [
    "Aurora",
    "Milo",
    "Juno",
    "Kai",
    "Sasha",
    "Nova",
    "Remy",
    "Ivy",
    "Leo",
    "Mara",
    "Theo",
    "Zara",
    "Orin",
    "Lena",
    "Felix",
    "Cleo",
]
LAST = ["Vale", "Brook", "Hart", "Stone", "Reed", "Fox", "Lane", "Frost", "Wren", "Cole"]
CLUSTER_TAGS = [
    ["rock", "guitar", "alternative", "indie"],
    ["electronic", "dance", "synth", "club"],
    ["hip_hop", "rap", "beats", "urban"],
    ["folk", "acoustic", "singer_songwriter", "mellow"],
    ["jazz", "saxophone", "smooth", "lounge"],
    ["metal", "heavy", "loud", "riffs"],
    ["pop", "catchy", "radio", "upbeat"],
    ["ambient", "chill", "atmospheric", "instrumental"],
]
# mean of (danceability, energy, speechiness, acousticness, instrumentalness, liveness, valence)
CLUSTER_AUDIO = np.array(
    [
        [0.45, 0.80, 0.05, 0.10, 0.05, 0.20, 0.45],
        [0.80, 0.85, 0.06, 0.05, 0.30, 0.15, 0.65],
        [0.80, 0.65, 0.30, 0.15, 0.00, 0.18, 0.55],
        [0.50, 0.30, 0.04, 0.85, 0.05, 0.15, 0.40],
        [0.55, 0.35, 0.05, 0.70, 0.45, 0.20, 0.55],
        [0.35, 0.95, 0.08, 0.02, 0.10, 0.25, 0.30],
        [0.70, 0.70, 0.07, 0.15, 0.00, 0.15, 0.75],
        [0.30, 0.20, 0.03, 0.60, 0.85, 0.12, 0.20],
    ]
)


def generate_sample_dataset(
    out_dir: str | Path,
    n_tracks: int = 1500,
    n_users: int = 1500,
    seed: int = 7,
) -> tuple[Path, Path]:
    """Write ``Music Info.csv`` and ``User Listening History.csv`` into ``out_dir``."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_clusters = len(CLUSTER_TAGS)

    # artists belong to a cluster
    n_artists = max(n_clusters * 6, n_tracks // 12)
    artist_cluster = rng.integers(0, n_clusters, n_artists)
    artist_names = _unique_names(rng, n_artists, FIRST, LAST)

    track_artist = rng.integers(0, n_artists, n_tracks)
    track_cluster = artist_cluster[track_artist]
    audio = np.clip(CLUSTER_AUDIO[track_cluster] + rng.normal(0, 0.09, (n_tracks, 7)), 0, 1)

    titles = _unique_names(rng, n_tracks, ADJECTIVES, NOUNS)
    tags = [
        ", ".join(
            list(rng.choice(CLUSTER_TAGS[c], size=3, replace=False))
            + ([str(rng.choice(sum(CLUSTER_TAGS, [])))] if rng.random() < 0.3 else [])
        )
        for c in track_cluster
    ]
    track_ids = np.array([f"TR{rng.integers(10**9, 10**10)}{i:05d}" for i in range(n_tracks)])

    songs = pd.DataFrame(
        {
            "track_id": track_ids,
            "name": titles,
            "artist": artist_names[track_artist],
            "spotify_preview_url": np.nan,  # no real audio in the synthetic set
            "spotify_id": [f"sp{i:06d}" for i in range(n_tracks)],
            "tags": tags,
            "genre": "synthetic",
            "year": rng.integers(1990, 2016, n_tracks),
            "duration_ms": rng.integers(120_000, 360_000, n_tracks),
            "danceability": audio[:, 0],
            "energy": audio[:, 1],
            "key": rng.integers(0, 12, n_tracks),
            "loudness": -4 - 10 * (1 - audio[:, 1]) + rng.normal(0, 1, n_tracks),
            "mode": rng.integers(0, 2, n_tracks),
            "speechiness": audio[:, 2],
            "acousticness": audio[:, 3],
            "instrumentalness": audio[:, 4],
            "liveness": audio[:, 5],
            "valence": audio[:, 6],
            "tempo": 70 + 100 * audio[:, 1] + rng.normal(0, 10, n_tracks),
            "time_signature": rng.choice([3, 4, 4, 4, 5], n_tracks),
        }
    )
    # a few exact duplicate rows so the cleaning stage has something to do
    songs = pd.concat([songs, songs.sample(5, random_state=seed)], ignore_index=True)

    # ---- listening history: users prefer 1-2 clusters; popularity is long-tailed
    popularity = rng.zipf(1.6, n_tracks).astype(float)
    popularity = np.minimum(popularity, 50)
    never_listened = rng.random(n_tracks) < 0.15  # exercise the cold-start path
    popularity[never_listened] = 0
    rows = []
    for u in range(n_users):
        favourites = rng.choice(n_clusters, size=rng.integers(1, 3), replace=False)
        weights = popularity * np.isin(track_cluster, favourites)
        weights = weights + 0.02 * popularity  # a little cross-taste noise
        weights = weights / weights.sum()
        n_listened = int(rng.integers(8, 40))
        chosen = rng.choice(n_tracks, size=n_listened, replace=False, p=weights)
        for t in chosen:
            rows.append((f"u{u:05d}", track_ids[t], int(1 + rng.poisson(3))))
    history = pd.DataFrame(rows, columns=["user_id", "track_id", "playcount"])
    # history rows for tracks that are not in the catalogue (real data has these too)
    junk = pd.DataFrame(
        {"user_id": ["u00000"] * 5, "track_id": [f"TRJUNK{i}" for i in range(5)], "playcount": 1}
    )
    history = pd.concat([history, junk], ignore_index=True)

    songs_path, history_path = out / "Music Info.csv", out / "User Listening History.csv"
    songs.to_csv(songs_path, index=False)
    history.to_csv(history_path, index=False)
    (out / "SYNTHETIC").write_text("Synthetic data generated by recsys.sample_data\n")
    return songs_path, history_path


def _unique_names(rng, n: int, left: list[str], right: list[str]) -> np.ndarray:
    names, seen = [], set()
    while len(names) < n:
        base = f"{rng.choice(left)} {rng.choice(right)}"
        candidate = base if base not in seen else f"{base} {len(seen) % 97}"
        if candidate in seen:
            candidate = f"{base} {rng.integers(100, 9999)}"
        seen.add(candidate)
        names.append(candidate)
    return np.asarray(names)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic demo dataset.")
    parser.add_argument("--out", default="data/sample")
    parser.add_argument("--tracks", type=int, default=1500)
    parser.add_argument("--users", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    songs, history = generate_sample_dataset(args.out, args.tracks, args.users, args.seed)
    print(f"wrote {songs} and {history}")


if __name__ == "__main__":
    main()
