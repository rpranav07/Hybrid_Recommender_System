"""Content-feature engineering: a fitted ColumnTransformer producing a sparse matrix."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from recsys import config


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its relative frequency in the training data.

    Equivalent to ``category_encoders.CountEncoder(normalize=True)`` but without the
    extra dependency; unseen categories map to 0.
    """

    def fit(self, X, y=None):  # noqa: N803 (sklearn convention)
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.frequencies_ = {
            col: frame[col].value_counts(normalize=True).to_dict() for col in self.columns_
        }
        return self

    def transform(self, X):  # noqa: N803
        frame = pd.DataFrame(X)
        columns = [
            frame[col].map(self.frequencies_[col]).fillna(0.0).to_numpy(dtype=float)
            for col in self.columns_
        ]
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def build_transformer() -> ColumnTransformer:
    """Unfitted transformer: frequency + one-hot + TF-IDF + scaling."""
    return ColumnTransformer(
        transformers=[
            ("frequency_encode", FrequencyEncoder(), config.FREQUENCY_ENCODE_COLS),
            ("ohe", OneHotEncoder(handle_unknown="ignore"), config.ONE_HOT_COLS),
            (
                "tfidf",
                TfidfVectorizer(max_features=config.TFIDF_MAX_FEATURES),
                config.TFIDF_COL,
            ),
            ("standard_scale", StandardScaler(), config.STANDARD_SCALE_COLS),
            ("min_max_scale", MinMaxScaler(), config.MIN_MAX_SCALE_COLS),
            ("passthrough", "passthrough", config.PASSTHROUGH_COLS),
        ],
        remainder="drop",
        n_jobs=-1,
    )


def fit_transformer(features: pd.DataFrame) -> ColumnTransformer:
    missing = _missing_columns(features)
    if missing:
        raise ValueError(f"Input data is missing required feature columns: {missing}")
    return build_transformer().fit(features)


def transform(transformer: ColumnTransformer, features: pd.DataFrame) -> csr_matrix:
    return csr_matrix(transformer.transform(features))


def save_transformer(transformer: ColumnTransformer, path) -> None:
    joblib.dump(transformer, path)


def load_transformer(path) -> ColumnTransformer:
    return joblib.load(path)


def _missing_columns(features: pd.DataFrame) -> list[str]:
    required = (
        config.FREQUENCY_ENCODE_COLS
        + config.ONE_HOT_COLS
        + [config.TFIDF_COL]
        + config.STANDARD_SCALE_COLS
        + config.MIN_MAX_SCALE_COLS
        + config.PASSTHROUGH_COLS
    )
    return [col for col in required if col not in features.columns]
