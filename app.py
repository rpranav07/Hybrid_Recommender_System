"""Streamlit front-end for the hybrid recommender.

Run with ``streamlit run app.py`` (after ``make demo`` or ``make pipeline``).
"""

from __future__ import annotations

import html
import string
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:  # allow `streamlit run app.py` without `pip install -e .`
    import recsys  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).parent / "src"))

from recsys.artifacts import ArtifactsNotFoundError, load_metadata, load_recommender
from recsys.config import FINGERPRINT_COLS, Paths
from recsys.hybrid import HybridRecommender, Recommendation

ROOT = Path(__file__).parent
FEATURE_LABELS = {
    "danceability": "Danceability",
    "energy": "Energy",
    "speechiness": "Speechiness",
    "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness",
    "liveness": "Liveness",
    "valence": "Valence (mood)",
}
SOUND, LISTENERS, INK_TRACK = "#3D3DEB", "#FF5A5F", "rgba(18,20,43,.12)"

st.set_page_config(page_title="Hybrid Music Recommender", page_icon="🎧", layout="wide")
st.markdown(
    f"<style>{(ROOT / 'assets' / 'styles.css').read_text()}</style>", unsafe_allow_html=True
)


# ------------------------------------------------------------------------------ helpers
def pretty(text: str) -> str:
    """Display form of a lower-cased name (keeps apostrophes intact, unlike str.title)."""
    return string.capwords(str(text))


def fingerprint_svg(values, color: str, track: str = INK_TRACK) -> str:
    """Tiny 7-bar 'sound fingerprint' (one bar per audio feature, accessible via aria-label)."""
    width, height, bar, gap = 80, 36, 8, 4
    bars = []
    label = []
    for i, (col, value) in enumerate(zip(FINGERPRINT_COLS, values, strict=True)):
        value = 0.0 if pd.isna(value) else float(min(max(value, 0.0), 1.0))
        x, bar_h = i * (bar + gap), max(2.0, value * height)
        bars.append(
            f'<rect x="{x}" y="0" width="{bar}" height="{height}" rx="2" fill="{track}"/>'
            f'<rect class="v" x="{x}" y="{height - bar_h:.1f}" width="{bar}" height="{bar_h:.1f}" '
            f'rx="2" fill="{color}"/>'
        )
        label.append(f"{FEATURE_LABELS[col]} {value:.0%}")
    return (
        f'<svg class="fp" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Sound fingerprint: {html.escape(", ".join(label))}">'
        f"<title>{html.escape(', '.join(label))}</title>{''.join(bars)}</svg>"
    )


def signal_row(label: str, value: float, kind: str) -> str:
    pct = 0 if pd.isna(value) else int(round(float(value) * 100))
    return (
        f'<div class="sig"><span>{label}</span>'
        f'<div class="bar"><i class="{kind}" style="width:{pct}%"></i></div><b>{pct}%</b></div>'
    )


@st.cache_resource(show_spinner="Loading models…")
def get_recommender(artifact_key: str, _mtime: float) -> HybridRecommender:
    paths = Paths.from_env()
    return load_recommender(paths)


@st.cache_data(show_spinner=False, max_entries=512)
def get_recommendation(_rec: HybridRecommender, track_id: str, k: int, weight_pct: int):
    return _rec.recommend(track_id, k=k, collaborative_weight=weight_pct / 100)


def set_track(track_id: str) -> None:
    st.session_state["track_id"] = track_id


def on_pick() -> None:
    choice = st.session_state.get("search_choice")
    if choice:
        set_track(choice)


# ------------------------------------------------------------------------------ load
paths = Paths.from_env()
try:
    mtime = paths.cleaned_songs.stat().st_mtime if paths.cleaned_songs.exists() else 0.0
    recommender = get_recommender(str(paths.artifact_dir.resolve()), mtime)
except ArtifactsNotFoundError as exc:
    st.error("The recommender isn't set up yet.")
    st.code(
        "make demo      # bundled synthetic sample, ready in seconds\nmake pipeline  # full dataset (see README)",
        language="bash",
    )
    st.caption(str(exc))
    st.stop()
except Exception as exc:  # corrupted/mismatched artifacts
    st.error(f"Could not load the recommender artifacts: {exc}")
    st.stop()

metadata = load_metadata(paths)

# ------------------------------------------------------------------------------ hero
st.markdown(
    """
<div class="hero">
  <h1>Find the next song<br>you'll actually play.</h1>
  <p>Pick a track and get recommendations that blend how songs <em>sound</em> with who else
  <em>listens</em> to them.</p>
  <div class="legend"><span class="s">Sound &amp; metadata similarity</span>
  <span class="l">Listener-behaviour similarity</span></div>
</div>
""",
    unsafe_allow_html=True,
)

if metadata.get("synthetic"):
    st.info(
        "Demo mode: this runs on a small **synthetic** dataset (invented songs, no audio previews). "
        "Run the pipeline on the full dataset for real music.",
        icon="🧪",
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tracks in catalogue", f"{recommender.n_tracks:,}")
c2.metric("With listening data", f"{recommender.n_tracks_with_listening_data:,}")
c3.metric("Listeners", f"{recommender.n_users:,}")
c4.metric("Listening records", f"{recommender.n_interactions:,}")

st.write("")

# ------------------------------------------------------------------------------ search
query = st.text_input(
    "Search a song or artist",
    placeholder="e.g. a song title, an artist, or both",
    key="query",
    help="Every word you type must appear in the song or artist name.",
)
if query.strip():
    results = recommender.search(query, limit=25)
    if results.empty:
        st.info(f"No tracks match “{query}”. Try fewer words or check the spelling.")
    else:
        labels = {
            r.track_id: f"{pretty(r.name)} — {pretty(r.artist)}" for r in results.itertuples()
        }
        st.selectbox(
            f"{len(results)} match{'es' if len(results) != 1 else ''} — choose one",
            options=list(labels),
            format_func=labels.get,
            index=None,
            placeholder="Choose a track",
            key="search_choice",
            on_change=on_pick,
        )

# ------------------------------------------------------------------------------ sidebar
track_id = st.session_state.get("track_id")
has_listening = bool(track_id) and recommender.has_listening_data(track_id)

with st.sidebar:
    st.header("Settings")
    k = st.select_slider("Number of recommendations", options=[5, 10, 15, 20], value=10)
    weight_pct = st.slider(
        "Listener-behaviour weight",
        min_value=0,
        max_value=100,
        value=50,
        step=10,
        format="%d%%",
        disabled=bool(track_id) and not has_listening,
        help="0% ranks purely by how songs sound. 100% ranks purely by overlap in who listens. "
        "Tracks with no listening data always use sound similarity only.",
    )
    st.caption(
        "Higher listener weight favours songs people with similar taste play; "
        "lower weight favours songs that sound alike."
    )

# ------------------------------------------------------------------------------ empty state
if not track_id:
    popular = recommender.popular_tracks(4)
    st.markdown(
        '<div class="empty"><strong>Nothing selected yet.</strong> Search above, or start with one '
        "of the most-listened tracks in this dataset:</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(popular))
    for col, row in zip(cols, popular.itertuples(), strict=False):
        col.button(
            f"{pretty(row.name)} — {pretty(row.artist)}",
            key=f"pop_{row.track_id}",
            on_click=set_track,
            args=(row.track_id,),
        )
    st.stop()

# ------------------------------------------------------------------------------ recommend
try:
    with st.spinner("Finding similar songs…"):
        result: Recommendation = get_recommendation(recommender, track_id, k, weight_pct)
except (KeyError, ValueError) as exc:
    st.error(f"Couldn't generate recommendations: {exc}")
    st.stop()

seed = result.seed
strategy_text = (
    f"Hybrid · {int(result.collaborative_weight * 100)}% listener behaviour"
    if result.strategy == "hybrid"
    else "Sound similarity only"
)

seed_year = f" · {int(seed['year'])}" if pd.notna(seed["year"]) else ""

with st.container(key="seed"):
    left, right = st.columns([5, 2])
    with left:
        st.markdown(
            f'<p class="seed-title">{html.escape(pretty(seed["name"]))}</p>'
            f'<p class="seed-meta">{html.escape(pretty(seed["artist"]))}{seed_year}</p>'
            f'<span class="badge">{html.escape(strategy_text)}</span>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            fingerprint_svg(seed[FINGERPRINT_COLS].to_numpy(), "#F2F3F8", "rgba(242,243,248,.18)"),
            unsafe_allow_html=True,
        )
    if isinstance(seed["spotify_preview_url"], str) and seed["spotify_preview_url"].startswith(
        "http"
    ):
        st.audio(seed["spotify_preview_url"])
    for note in result.notes:
        st.caption(note)

tab_recs, tab_profile, tab_how = st.tabs(["Recommendations", "Sound profile", "How it works"])

with tab_recs:
    items = result.items
    grid = st.columns(2)
    for i, row in enumerate(items.itertuples(), start=1):
        with grid[(i - 1) % 2], st.container(key=f"rec_{i}"):
            year = f" · {int(row.year)}" if pd.notna(row.year) else ""
            rows = signal_row("Sound", row.content_score, "s")
            if result.strategy == "hybrid":
                rows += signal_row("Listeners", row.collaborative_score, "l")
            st.markdown(
                f'<div class="rec-head"><div class="rec-left"><span class="rec-rank">{i}</span>'
                f'<div><p class="rec-title">{html.escape(pretty(row.name))}</p>'
                f'<div class="rec-meta">{html.escape(pretty(row.artist))}{year}</div></div></div>'
                f"{fingerprint_svg([getattr(row, c) for c in FINGERPRINT_COLS], SOUND)}</div>{rows}",
                unsafe_allow_html=True,
            )
            url = row.spotify_preview_url
            if isinstance(url, str) and url.startswith("http"):
                st.audio(url)
            else:
                st.markdown(
                    '<div class="no-preview">Preview unavailable</div>', unsafe_allow_html=True
                )

    export = items.assign(
        name=items["name"].map(pretty),
        artist=items["artist"].map(pretty),
    )[["name", "artist", "year", "score", "content_score", "collaborative_score"]]
    st.download_button(
        "Download as CSV",
        export.to_csv(index=False).encode("utf-8"),
        file_name="recommendations.csv",
        mime="text/csv",
    )

with tab_profile:
    profile = pd.DataFrame(
        {
            "Seed track": seed[FINGERPRINT_COLS].astype(float).to_numpy(),
            "Average of recommendations": result.items[FINGERPRINT_COLS].mean().to_numpy(),
        },
        index=[FEATURE_LABELS[c] for c in FINGERPRINT_COLS],
    )
    st.bar_chart(profile, color=["#12142B", SOUND], stack=False)
    st.caption(
        "Audio features are on a 0–1 scale. Recommendations that share the seed's profile "
        "were pulled in by sound similarity; differences usually come from listener behaviour."
    )

with tab_how:
    st.markdown(
        """
**Two signals, one ranking.**

1. **Sound & metadata (content-based).** Each track is a vector of audio features (danceability,
   energy, tempo, loudness…), release-year frequency, artist, key, and TF-IDF of Last.fm tags.
   Songs are compared with cosine similarity. This works for every track in the catalogue.
2. **Listener behaviour (collaborative).** Tracks are compared by *who played them*, using
   item-item cosine similarity over a track × listener playcount matrix. This only exists for
   tracks that appear in the listening history.
3. **Blend.** Both signals are min-max scaled for the query, then combined:
   `score = (1 − w) · sound + w · listeners`, where *w* is the slider in the sidebar.

**Cold start.** If the chosen track has no listening data, the app transparently falls back to
sound similarity only.

**Reading the bars.** *Sound* and *Listeners* are raw cosine similarities (0–100%). The overall
rank uses the scaled blend, so a high-ranked song can still have a modest raw similarity.
"""
    )
