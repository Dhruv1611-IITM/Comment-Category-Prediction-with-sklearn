"""
api/app.py
----------
FastAPI service exposing a /predict endpoint.

Start with:
    uvicorn src.api.app:app --reload
"""

from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODEL_DIR, COLS_TO_DROP, ENSEMBLE_WEIGHTS, BEST_THRESHOLDS
from src.features.feature_engineering import build_tabular_features, drop_raw_columns

log = logging.getLogger("uvicorn.error")

# ── Global model store ────────────────────────────────────────────────────────
_MODELS: dict[str, Any] = {}

LABEL_MAP = {
    0: "Non-toxic",
    1: "Toxic",
    2: "Severely toxic",
    3: "Obscene / Threat",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading models …")
    try:
        _MODELS["pre"]  = joblib.load(MODEL_DIR / "preprocessor.joblib")
        _MODELS["sgd"]  = joblib.load(MODEL_DIR / "sgd_log.joblib")
        _MODELS["lgbm"] = joblib.load(MODEL_DIR / "lgbm.joblib")
        _MODELS["meta"] = joblib.load(MODEL_DIR / "meta_model.joblib")
        log.info("Models loaded ✓")
    except FileNotFoundError as e:
        log.error(f"Model file missing: {e}. Run `python -m src.models.train` first.")
    yield
    _MODELS.clear()


app = FastAPI(
    title="Comment Category Predictor",
    description="Predicts toxicity category for online comments.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────

class CommentInput(BaseModel):
    comment:    str             = Field(..., description="Raw comment text")
    upvote:     int             = Field(0,   ge=0)
    downvote:   int             = Field(0,   ge=0)
    if_1:       float           = Field(0.0)
    if_2:       float           = Field(0.0)
    emoticon_1: int             = Field(0,   ge=0)
    emoticon_2: int             = Field(0,   ge=0)
    emoticon_3: int             = Field(0,   ge=0)
    race:       str             = Field("none")
    religion:   str             = Field("none")
    gender:     str             = Field("none")
    disability: bool            = Field(False)
    created_date: str           = Field("2020-01-01", description="ISO date string")
    post_id:    int             = Field(0)

    model_config = {"json_schema_extra": {
        "example": {
            "comment": "This is a hateful remark against everyone",
            "upvote": 10, "downvote": 3,
            "if_1": 0.5, "if_2": 0.2,
            "emoticon_1": 1, "emoticon_2": 0, "emoticon_3": 0,
            "race": "none", "religion": "none", "gender": "none",
            "disability": False, "created_date": "2021-06-15", "post_id": 42,
        }
    }}


class PredictionOutput(BaseModel):
    predicted_label:    int
    predicted_category: str
    probabilities:      dict[str, float]
    method:             str


# ── Helper ────────────────────────────────────────────────────────────────────

def _row_to_df(data: CommentInput) -> pd.DataFrame:
    return pd.DataFrame([data.model_dump()])


def _predict(df: pd.DataFrame, method: str) -> PredictionOutput:
    if not _MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    df = build_tabular_features(df)
    df = drop_raw_columns(df, COLS_TO_DROP)
    X  = _MODELS["pre"].transform(df)

    sgd  = _MODELS["sgd"]
    lgbm = _MODELS["lgbm"]
    meta = _MODELS["meta"]

    if method == "ensemble":
        w_sgd, w_lgb = ENSEMBLE_WEIGHTS
        probs  = w_sgd * sgd.predict_proba(X) + w_lgb * lgbm.predict_proba(X)
        scaled = probs * np.array(BEST_THRESHOLDS)
        label  = int(np.argmax(scaled, axis=1)[0])
        prob_dict = {LABEL_MAP[i]: round(float(probs[0, i]), 4) for i in range(4)}
    else:  # stacking
        log_probs = sgd.predict_proba(X)
        lgb_probs = lgbm.predict_proba(X)
        X_meta    = np.hstack([log_probs, lgb_probs])
        label     = int(meta.predict(X_meta)[0])
        raw       = (log_probs + lgb_probs) / 2
        prob_dict = {LABEL_MAP[i]: round(float(raw[0, i]), 4) for i in range(4)}

    return PredictionOutput(
        predicted_label=label,
        predicted_category=LABEL_MAP[label],
        probabilities=prob_dict,
        method=method,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "message": "Comment Category Predictor API"}


@app.get("/health", tags=["health"])
def health():
    loaded = list(_MODELS.keys())
    return {"models_loaded": loaded, "ready": len(loaded) == 4}


@app.post("/predict", response_model=PredictionOutput, tags=["inference"])
def predict_ensemble(payload: CommentInput):
    """Soft-voting ensemble (SGD + LightGBM) with threshold calibration."""
    return _predict(_row_to_df(payload), method="ensemble")


@app.post("/predict/stack", response_model=PredictionOutput, tags=["inference"])
def predict_stack(payload: CommentInput):
    """Two-layer stacking prediction (meta Logistic Regression)."""
    return _predict(_row_to_df(payload), method="stack")


@app.post("/predict/batch", tags=["inference"])
def predict_batch(comments: list[CommentInput], method: str = "ensemble"):
    """Batch prediction endpoint."""
    if method not in ("ensemble", "stack"):
        raise HTTPException(status_code=400, detail="method must be 'ensemble' or 'stack'")
    df = pd.DataFrame([c.model_dump() for c in comments])
    return [_predict(df.iloc[[i]], method=method) for i in range(len(df))]
