"""Offline evaluation of content-only, collaborative-only, hybrid and popularity baselines.

Protocol (seed-conditioned retrieval, user-level split)
-------------------------------------------------------
1. Split *users* into train and test. The collaborative signal is built **only** from
   train users, so held-out behaviour cannot leak into the similarity scores.
2. For every eligible test user (>= ``min_interactions`` catalogue tracks), the seed is the
   track they played most; the remaining tracks they listened to are the relevant set.
3. Each strategy ranks the catalogue for that seed; we score the top-``k`` list.

What this measures: "given one song a listener loves, can the system surface other songs
that listener also played?". It does **not** measure personalised recommendation, and
listening history is a noisy proxy for preference.

Metrics: Precision@k, Recall@k, NDCG@k, HitRate@k, item coverage (share of the catalogue
ever recommended) and intra-list diversity (1 - mean pairwise content cosine within a list).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.artifacts import load_recommender
from recsys.config import Paths
from recsys.hybrid import HybridRecommender


# ----------------------------------------------------------------------------- metrics
def precision_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return len(set(ranked[:k].tolist()) & relevant) / k


def recall_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return len(set(ranked[:k].tolist()) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    gains = np.array([1.0 if int(i) in relevant else 0.0 for i in ranked[:k]])
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float((gains * discounts).sum())
    ideal_hits = min(len(relevant), k)
    idcg = float((1.0 / np.log2(np.arange(2, ideal_hits + 2))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def hit_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return float(bool(set(ranked[:k].tolist()) & relevant))


# ------------------------------------------------------------------------- evaluation
@dataclass(frozen=True)
class EvalCase:
    seed_pos: int
    relevant: set[int]


def build_cases(
    rec: HybridRecommender, test_users: np.ndarray, min_interactions: int
) -> list[EvalCase]:
    """Seed/relevant pairs from held-out users, in catalogue-position space."""
    raw = rec.raw_interactions.tocsc()
    row_to_pos = np.full(len(rec.track_ids), -1, dtype=np.int64)
    has_row = rec._interaction_row >= 0
    row_to_pos[rec._interaction_row[has_row]] = np.flatnonzero(has_row)

    cases = []
    for user in test_users:
        start, end = raw.indptr[user], raw.indptr[user + 1]
        rows, plays = raw.indices[start:end], raw.data[start:end]
        positions = row_to_pos[rows]
        keep = positions >= 0
        positions, plays = positions[keep], plays[keep]
        if len(positions) < min_interactions:
            continue
        seed = int(positions[np.argmax(plays)])
        relevant = {int(p) for p in positions if p != seed}
        cases.append(EvalCase(seed, relevant))
    return cases


def evaluate(
    rec: HybridRecommender,
    k: int = 10,
    weights: tuple[float, ...] = (0.25, 0.5, 0.75),
    test_fraction: float = 0.2,
    max_cases: int = 1000,
    min_interactions: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Run the protocol and return one row of metrics per strategy."""
    rng = np.random.default_rng(seed)
    n_users = rec.n_users
    users = rng.permutation(n_users)
    n_test = max(1, int(n_users * test_fraction))
    test_users, train_users = users[:n_test], np.sort(users[n_test:])

    # recommender whose collaborative signal never saw the test users
    train_matrix = rec.raw_interactions[:, train_users]
    train_rec = HybridRecommender(rec.songs, rec.content_matrix, train_matrix, rec.track_ids)

    cases = build_cases(rec, test_users, min_interactions)[:max_cases]
    if not cases:
        raise ValueError("No evaluable users; lower min_interactions or use more data.")

    popularity_rank = np.argsort(-train_rec._listeners, kind="stable")
    strategies: dict[str, float | None] = {"content_only": 0.0, "collaborative_only": 1.0}
    for w in weights:
        strategies[f"hybrid_w{w:g}"] = w

    results: dict[str, list[dict[str, float]]] = {"popularity": [], **{s: [] for s in strategies}}
    recommended: dict[str, set[int]] = {name: set() for name in results}

    for case in cases:
        comp = train_rec.components(train_rec.songs.iloc[case.seed_pos]["track_id"])
        lists = {}
        top_pop = popularity_rank[popularity_rank != case.seed_pos][:k]
        lists["popularity"] = top_pop
        for name, w in strategies.items():
            if comp.collaborative is None:  # seed unseen by train users -> content fallback
                lists[name] = train_rec.rank(comp, 0.0, k)
            else:
                lists[name] = train_rec.rank(comp, w, k)
        for name, ranked in lists.items():
            recommended[name].update(int(p) for p in ranked)
            results[name].append(
                {
                    "precision": precision_at_k(ranked, case.relevant, k),
                    "recall": recall_at_k(ranked, case.relevant, k),
                    "ndcg": ndcg_at_k(ranked, case.relevant, k),
                    "hit_rate": hit_at_k(ranked, case.relevant, k),
                    "diversity": train_rec.intra_list_diversity(ranked),
                }
            )

    rows = []
    for name, per_case in results.items():
        frame = pd.DataFrame(per_case)
        rows.append(
            {
                "strategy": name,
                f"precision@{k}": frame["precision"].mean(),
                f"recall@{k}": frame["recall"].mean(),
                f"ndcg@{k}": frame["ndcg"].mean(),
                f"hit_rate@{k}": frame["hit_rate"].mean(),
                "coverage": len(recommended[name]) / train_rec.n_tracks,
                "diversity": frame["diversity"].mean(),
                "n_cases": len(per_case),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def to_markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    header = "| strategy | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    for name, row in table.iterrows():
        cells = [f"{row[c]:.0f}" if c == "n_cases" else f"{row[c]:.4f}" for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--artifact-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--max-cases", type=int, default=1000)
    parser.add_argument("--out", default="reports/evaluation.md")
    args = parser.parse_args(argv)

    env = Paths.from_env()
    paths = Paths(
        data_dir=Path(args.data_dir) if args.data_dir else env.data_dir,
        artifact_dir=Path(args.artifact_dir) if args.artifact_dir else env.artifact_dir,
    )
    table = evaluate(load_recommender(paths), k=args.k, max_cases=args.max_cases)
    markdown = to_markdown(table)
    print(markdown)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown + "\n")


if __name__ == "__main__":
    main()
