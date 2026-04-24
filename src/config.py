"""
Central configuration for the comment-category-predictor project.
Edit paths and hyperparameters here; everything else imports from this module.
"""
import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
PROC_DIR   = DATA_DIR / "processed"
MODEL_DIR  = BASE_DIR / "models"

TRAIN_PATH  = RAW_DIR / "train.csv"
TEST_PATH   = RAW_DIR / "test.csv"
SAMPLE_PATH = RAW_DIR / "Sample.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ── Feature engineering ───────────────────────────────────────────────────────
COLS_TO_DROP = ["created_date", "post_id", "emoticon_1", "emoticon_2", "emoticon_3"]
CAT_COLS     = ["race", "religion", "gender"]
NUM_COLS     = ["upvote", "downvote", "if_1", "if_2", "engagement", "emoji_count", "comment_len"]

# ── TF-IDF ────────────────────────────────────────────────────────────────────
TFIDF_CHAR_PARAMS = dict(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=3,
    max_features=40_000,
    sublinear_tf=True,
    strip_accents="unicode",
    dtype="float32",
)
TFIDF_WORD_PARAMS = dict(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    max_features=20_000,
    sublinear_tf=True,
    strip_accents="unicode",
    dtype="float32",
)

# ── Models ────────────────────────────────────────────────────────────────────
SGD_LOG_PARAMS = dict(
    loss="log_loss",
    penalty="elasticnet",
    alpha=3e-5,
    l1_ratio=0.15,
    class_weight="balanced",
    max_iter=5000,
    tol=1e-4,
    n_jobs=-1,
    random_state=42,
)

LGBM_PARAMS = dict(
    objective="multiclass",
    num_class=4,
    boosting_type="gbdt",
    n_estimators=500,
    learning_rate=0.05,
    max_bin=63,
    num_leaves=31,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

# Soft-voting weights  (SGD : LightGBM)
ENSEMBLE_WEIGHTS = (0.30, 0.70)

# Per-class threshold calibration array (shape [4])
BEST_THRESHOLDS = [1.06954888, 0.79069149, 1.33918062, 0.74278295]

# ── Training ──────────────────────────────────────────────────────────────────
TEST_SIZE   = 0.3
RANDOM_SEED = 42
