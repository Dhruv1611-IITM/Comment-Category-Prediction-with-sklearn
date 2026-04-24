"""
Unit tests for feature engineering utilities.
Run with: pytest tests/
"""

import pytest
import pandas as pd
import numpy as np

from src.features.feature_engineering import (
    strip_html,
    remove_urls,
    remove_punctuation,
    expand_slang,
    count_emojis,
    clean_text,
    build_tabular_features,
    drop_raw_columns,
)


# ── Text cleaning tests ───────────────────────────────────────────────────────

def test_strip_html():
    assert strip_html("<b>hello</b>") == "hello"
    assert strip_html("no tags") == "no tags"
    assert strip_html(123) == 123  # non-string passthrough


def test_remove_urls():
    assert remove_urls("visit https://example.com today") == "visit  today"
    assert remove_urls("no url here") == "no url here"


def test_remove_punctuation():
    assert remove_punctuation("Hello, world!") == "Hello world"


def test_expand_slang():
    assert "laughing out loud" in expand_slang("lol that was funny")
    assert "be right back" in expand_slang("brb")


def test_count_emojis():
    assert count_emojis("Hello 🌍") == 1
    assert count_emojis("No emojis") == 0
    assert count_emojis(None) == 0


def test_clean_text_pipeline():
    raw = "<b>Hello!</b> Visit https://example.com lol 🎉"
    cleaned = clean_text(raw)
    assert "hello" in cleaned
    assert "https" not in cleaned
    assert "<b>" not in cleaned
    assert "laughing out loud" in cleaned


# ── Tabular feature engineering tests ────────────────────────────────────────

@pytest.fixture()
def sample_df():
    return pd.DataFrame({
        "comment": ["Hello world lol", None],
        "upvote": [10, 5],
        "downvote": [2, 1],
        "if_1": [0.5, 0.1],
        "if_2": [0.3, 0.2],
        "emoticon_1": [3, 0],
        "emoticon_2": [1, 0],
        "emoticon_3": [2, 0],
        "race": ["none", "asian"],
        "religion": ["none", "none"],
        "gender": ["male", "none"],
        "disability": [True, False],
        "created_date": ["2021-06-15", "2020-01-01"],
        "post_id": [1, 2],
    })


def test_build_tabular_features_columns(sample_df):
    df = build_tabular_features(sample_df)
    expected_new = [
        "race_mentioned", "religion_mentioned", "gender_mentioned",
        "engagement", "emo1_present", "emo1_intensity",
        "emo2_present", "emo2_intensity", "emo3_present", "emo3_intensity",
        "emoji_count", "has_emoji", "comment_len", "disability",
    ]
    for col in expected_new:
        assert col in df.columns, f"Missing column: {col}"


def test_race_mentioned_binary(sample_df):
    df = build_tabular_features(sample_df)
    assert df["race_mentioned"].iloc[0] == 0   # "none" → 0
    assert df["race_mentioned"].iloc[1] == 1   # "asian" → 1


def test_engagement_sum(sample_df):
    df = build_tabular_features(sample_df)
    assert df["engagement"].iloc[0] == 12      # 10 + 2


def test_disability_int(sample_df):
    df = build_tabular_features(sample_df)
    assert df["disability"].dtype in (np.int64, np.int32, int)
    assert df["disability"].iloc[0] == 1
    assert df["disability"].iloc[1] == 0


def test_comment_null_filled(sample_df):
    df = build_tabular_features(sample_df)
    assert df["comment"].iloc[1] == ""  # NaN → ""


def test_drop_raw_columns(sample_df):
    cols = ["post_id", "created_date"]
    df = drop_raw_columns(sample_df, cols)
    for col in cols:
        assert col not in df.columns
