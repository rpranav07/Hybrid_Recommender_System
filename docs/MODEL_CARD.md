# Model card: Spotify Hybrid Recommender

## Summary
Item-to-item music recommender. Input: one seed track. Output: the top-k most similar tracks, scored by a weighted blend of content similarity and listener-behaviour similarity.

## Intended use
Portfolio/educational demonstration of hybrid recommendation, evaluation and deployment. Not intended for production music discovery or for any decision about people.

## Data
- Track metadata, Spotify audio features and Last.fm tags (`Music Info.csv`).
- User listening history: `(user_id, track_id, playcount)` triplets (`User Listening History.csv`), ≈600 MB.
- Source: Kaggle `undefinenull/million-song-dataset-spotify-lastfm` (per the original notebooks).
- The repository also ships a **synthetic** sample dataset for demos and tests; it contains no real songs or people.

## Method
Content: `ColumnTransformer` (frequency-encoded year; one-hot artist, key, time signature; TF-IDF tags capped at 85 terms; standard-scaled duration/loudness/tempo; min-max-scaled audio features; mode) → cosine similarity.
Collaborative: cosine similarity between rows of the sparse track × user playcount matrix.
Hybrid: per-query min-max scaling and a convex combination; weight set by the user. Content-only fallback when the seed has no listening data.

## Evaluation
Seed-conditioned retrieval with a user-level train/test split (see README). Metrics: Precision/Recall/NDCG/HitRate@k, coverage, intra-list diversity. Compared against popularity, content-only and collaborative-only baselines. Results on the real dataset must be generated with `make evaluate`; the numbers in the README come from synthetic data and verify the harness only.

## Limitations and risks
- **Popularity and exposure bias.** Playcount-based similarity favours already-popular tracks; popular artists' listeners dominate the signal.
- **Era and genre skew.** The data is an older snapshot of mostly Western pop/rock; it will under-serve other genres and recent music.
- **Proxy label.** A track a user played is not necessarily a track they liked.
- **No fairness analysis** across artists, genres or regions has been performed.
- **Privacy.** The history is pseudonymous user IDs; no personal data is collected by the app.
- **Preview URLs** in the dataset may be dead.

## Maintenance
No online learning. Re-run the pipeline when data changes; `dvc.yaml` declares the dependencies so stale artifacts are detected.
