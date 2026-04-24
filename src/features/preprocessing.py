"""
preprocessing.py
----------------
Sklearn-compatible transformers for imputation, encoding, scaling,
log-transformation, and TF-IDF vectorisation.
"""

import gc
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    CAT_COLS, NUM_COLS,
    TFIDF_CHAR_PARAMS, TFIDF_WORD_PARAMS,
)

# Columns that receive log1p treatment
LOG_COLS = ["upvote", "downvote", "if_1", "if_2", "engagement", "emoji_count", "comment_len"]


# ── Step 1: Imputation ────────────────────────────────────────────────────────

def build_imputer() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("imputer",  SimpleImputer(strategy="most_frequent"), CAT_COLS),
            ("text_imp", SimpleImputer(strategy="constant", fill_value=""), ["comment"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


# ── Step 2: Log-transform ─────────────────────────────────────────────────────

def apply_log1p(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = cols or LOG_COLS
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    return df


# ── Step 3: Encoding ──────────────────────────────────────────────────────────

def build_encoder() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("encoder", OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


# ── Step 4: Scaling ───────────────────────────────────────────────────────────

def build_scaler() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("scaler", StandardScaler(), LOG_COLS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


# ── Step 5: TF-IDF vectorisers ────────────────────────────────────────────────

def build_text_vectorizer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("tfidf_char", TfidfVectorizer(**TFIDF_CHAR_PARAMS), "comment"),
            ("tfidf_word", TfidfVectorizer(**TFIDF_WORD_PARAMS), "comment"),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


# ── Combined pipeline: fit + transform ───────────────────────────────────────

class Preprocessor:
    """
    Orchestrates all preprocessing steps.

    Usage
    -----
    pre = Preprocessor()
    X_train, X_val = pre.fit_transform(df_train, df_val)
    X_test         = pre.transform(df_test)
    """

    def __init__(self) -> None:
        self.imputer      = build_imputer()
        self.encoder      = build_encoder()
        self.scaler       = build_scaler()
        self.text_vect    = build_text_vectorizer()
        self._fitted      = False

    # ── private helpers ───────────────────────────────────────────────────────

    def _impute(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            return self.imputer.fit_transform(df)
        return self.imputer.transform(df)

    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            return self.encoder.fit_transform(df)
        return self.encoder.transform(df)

    def _scale(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            return self.scaler.fit_transform(df)
        return self.scaler.transform(df)

    def _vectorize_text(self, df: pd.DataFrame, fit: bool):
        if fit:
            return self.text_vect.fit_transform(df)
        return self.text_vect.transform(df)

    def _process_one(self, df: pd.DataFrame, fit: bool):
        # keep a reference to the raw imputed frame for text vectorisation
        imputed = self._impute(df, fit=fit)
        text_mat = self._vectorize_text(imputed, fit=fit).tocsr()

        # tabular path: log → encode → scale → drop comment
        tabular = apply_log1p(imputed)
        tabular = self._encode(tabular, fit=fit)
        tabular = self._scale(tabular, fit=fit)
        tabular = tabular.drop(columns=["comment"], errors="ignore")

        # combine sparse
        struct = csr_matrix(tabular.to_numpy(dtype=np.float32))
        combined = hstack([struct, text_mat], format="csr").astype(np.float32)

        del struct, text_mat
        gc.collect()
        return combined

    # ── public API ────────────────────────────────────────────────────────────

    def fit_transform(self, train_df: pd.DataFrame, *extra_dfs: pd.DataFrame):
        """
        Fit on train_df, then transform it plus any extra DataFrames.
        Returns (train_matrix, *extra_matrices).
        """
        train_mat = self._process_one(train_df, fit=True)
        self._fitted = True
        extras = [self._process_one(d, fit=False) for d in extra_dfs]
        if extras:
            return (train_mat, *extras)
        return train_mat

    def transform(self, df: pd.DataFrame):
        if not self._fitted:
            raise RuntimeError("Call fit_transform first.")
        return self._process_one(df, fit=False)
