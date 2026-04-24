# Comment Category Predictor 🗨️

Multi-class text classification pipeline that predicts the **toxicity category** of online comments.  
Best leaderboard score achieved with this approach: **0.82958 macro F1**.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Repository Structure](#repository-structure)
3. [Quickstart](#quickstart)
4. [Data Setup](#data-setup)
5. [Feature Engineering](#feature-engineering)
6. [Modelling](#modelling)
7. [API Usage](#api-usage)
8. [Running Tests](#running-tests)
9. [Configuration](#configuration)

---

## Problem Statement

Given a comment and a set of metadata columns (votes, emoticons, demographic tags), predict one of four categories:

| Label | Category            |
|-------|---------------------|
| 0     | Non-toxic           |
| 1     | Toxic               |
| 2     | Severely toxic      |
| 3     | Obscene / Threat    |

---

## Repository Structure

```
comment-category-predictor/
├── data/
│   ├── raw/                  ← place train.csv, test.csv, Sample.csv here
│   └── processed/            ← auto-generated intermediate files
├── models/                   ← saved .joblib artefacts (auto-generated)
├── notebooks/
│   └── exploration.ipynb     ← original EDA notebook
├── scripts/                  ← one-off utility scripts
├── src/
│   ├── config.py             ← central configuration (paths, hyperparameters)
│   ├── api/
│   │   └── app.py            ← FastAPI service
│   ├── features/
│   │   ├── feature_engineering.py   ← tabular + text feature construction
│   │   └── preprocessing.py         ← sklearn transformers + Preprocessor class
│   └── models/
│       ├── train.py          ← end-to-end training script
│       └── predict.py        ← submission file generation
├── tests/
│   └── test_features.py      ← unit tests
├── requirements.txt
├── Makefile
└── README.md
```

---

## Quickstart

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd comment-category-predictor

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
make install                   # or: pip install -r requirements.txt

# 4. Place your data files
cp /path/to/train.csv   data/raw/
cp /path/to/test.csv    data/raw/
cp /path/to/Sample.csv  data/raw/

# 5. Train
make train                     # or: python -m src.models.train

# 6. Generate submissions
make predict                   # or: python -m src.models.predict

# 7. Start the API server
make serve                     # or: uvicorn src.api.app:app --reload
```

---

## Data Setup

The competition data files must be placed in `data/raw/` **before** training:

```
data/raw/
├── train.csv     ← labelled training set (198 000 rows)
├── test.csv      ← held-out test set
└── Sample.csv    ← submission template
```

Expected columns in `train.csv`:

| Column        | Type    | Description                         |
|---------------|---------|-------------------------------------|
| post_id       | int     | Unique comment identifier           |
| comment       | str     | Raw comment text                    |
| created_date  | str     | ISO datetime of the comment         |
| upvote        | int     | Number of upvotes                   |
| downvote      | int     | Number of downvotes                 |
| emoticon_1/2/3| int     | Emoticon reaction counts            |
| if_1 / if_2   | float   | Interaction feature signals         |
| race          | str     | Detected race mention ("none" if absent) |
| religion      | str     | Detected religion mention           |
| gender        | str     | Detected gender mention             |
| disability    | bool    | Disability mention flag             |
| label         | int     | Target class {0, 1, 2, 3}           |

---

## Feature Engineering

All logic lives in `src/features/feature_engineering.py`.

### Tabular features constructed

| New Feature         | Description                                     |
|---------------------|-------------------------------------------------|
| `race_mentioned`    | Binary — was a race detected?                   |
| `religion_mentioned`| Binary — was a religion detected?               |
| `gender_mentioned`  | Binary — was a gender detected?                 |
| `engagement`        | `upvote + downvote` (total reactions)           |
| `emo{1,2,3}_present`| Binary — is emoticon present?                   |
| `emo{1,2,3}_intensity` | Clipped emoticon count                       |
| `emoji_count`       | Unicode emoji count in comment text             |
| `has_emoji`         | Binary version of `emoji_count`                 |
| `comment_len`       | Character length of cleaned comment             |

### Text cleaning pipeline

1. Lower-case
2. Strip HTML tags
3. Remove URLs
4. Remove punctuation
5. Expand internet slang (100+ mappings, e.g. `lol` → `laughing out loud`)

### Preprocessing steps

1. **Imputation** — mode for categorical, empty string for text, median for numeric  
2. **Log-transform** — `log1p` on right-skewed columns (upvote, downvote, engagement, …)  
3. **One-Hot Encoding** — race, religion, gender (drop first)  
4. **Standard Scaling** — log-transformed numeric columns  
5. **TF-IDF** — character n-gram (3–5) + word n-gram (1–2) combined, sparse CSR matrix  

---

## Modelling

### Models trained

| Model              | Notes                                             |
|--------------------|---------------------------------------------------|
| SGD (log-loss)     | ElasticNet regularisation, class-weight balanced  |
| LightGBM           | GBDT multiclass, 500 estimators                   |
| Meta LR (stacking) | Trained on OOF probabilities of SGD + LightGBM    |

### Ensemble strategies

**Soft-voting** — weighted average of SGD and LightGBM probabilities with per-class threshold calibration:
```
final_probs = 0.30 * sgd_probs + 0.70 * lgbm_probs
pred = argmax(final_probs * best_thresholds)
```

**Stacking** — concatenate val-set probabilities from both base models, train a meta Logistic Regression on top.

---

## API Usage

Start the server:
```bash
make serve
# → http://localhost:8000
# → Swagger docs: http://localhost:8000/docs
```

### Endpoints

| Method | Path              | Description                          |
|--------|-------------------|--------------------------------------|
| GET    | `/`               | Health check                         |
| GET    | `/health`         | Lists loaded models                  |
| POST   | `/predict`        | Ensemble prediction for one comment  |
| POST   | `/predict/stack`  | Stacking prediction for one comment  |
| POST   | `/predict/batch`  | Batch predictions                    |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "comment": "This is absolutely disgusting behaviour",
    "upvote": 5,
    "downvote": 0,
    "if_1": 0.1,
    "if_2": 0.2,
    "emoticon_1": 0,
    "emoticon_2": 0,
    "emoticon_3": 0,
    "race": "none",
    "religion": "none",
    "gender": "none",
    "disability": false,
    "created_date": "2022-03-10",
    "post_id": 99
  }'
```

### Example response

```json
{
  "predicted_label": 1,
  "predicted_category": "Toxic",
  "probabilities": {
    "Non-toxic": 0.1234,
    "Toxic": 0.6543,
    "Severely toxic": 0.1567,
    "Obscene / Threat": 0.0656
  },
  "method": "ensemble"
}
```

---

## Running Tests

```bash
make test
# or: pytest tests/ -v
```

Tests cover all text cleaning functions, tabular feature construction, and edge cases.

---

## Configuration

All tuneable parameters are in `src/config.py`:

```python
# Paths
TRAIN_PATH  = RAW_DIR / "train.csv"
TEST_PATH   = RAW_DIR / "test.csv"
SAMPLE_PATH = RAW_DIR / "Sample.csv"

# TF-IDF
TFIDF_CHAR_PARAMS = dict(ngram_range=(3, 5), max_features=40_000, ...)
TFIDF_WORD_PARAMS = dict(ngram_range=(1, 2), max_features=20_000, ...)

# Models
SGD_LOG_PARAMS = dict(loss="log_loss", alpha=3e-5, ...)
LGBM_PARAMS    = dict(n_estimators=500, learning_rate=0.05, ...)

# Ensemble
ENSEMBLE_WEIGHTS = (0.30, 0.70)          # SGD : LightGBM
BEST_THRESHOLDS  = [1.069, 0.790, 1.339, 0.742]
```

---

## Acknowledgements

Original analysis and model development done in Kaggle Notebooks environment.  
Leaderboard best: **macro F1 = 0.82958**.
