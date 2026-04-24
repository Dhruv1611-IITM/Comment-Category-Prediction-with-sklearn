"""
feature_engineering.py
-----------------------
All feature construction logic extracted from the notebook.
"""

import re
import string
import numpy as np
import pandas as pd

# ── Slang dictionary ──────────────────────────────────────────────────────────
SLANG_WORDS: dict[str, str] = {
    "a3": "anytime, anywhere, anyplace", "adih": "another day in hell",
    "afk": "away from keyboard", "afaik": "as far as i know",
    "asap": "as soon as possible", "asl": "age, sex, location",
    "atk": "at the keyboard", "atm": "at the moment",
    "bae": "before anyone else", "bak": "back at keyboard",
    "bbl": "be back later", "bbs": "be back soon",
    "bfn": "bye for now", "b4n": "bye for now",
    "brb": "be right back", "bruh": "bro", "brt": "be right there",
    "btw": "by the way", "bwl": "bursting with laughter",
    "csl": "can't stop laughing", "cu": "see you",
    "cul8r": "see you later", "cya": "see you",
    "dm": "direct message", "faq": "frequently asked questions",
    "fc": "fingers crossed", "fimh": "forever in my heart",
    "fomo": "fear of missing out", "fr": "for real",
    "fwiw": "for what it's worth", "fyp": "for you page",
    "fyi": "for your information", "g9": "genius",
    "gal": "get a life", "gg": "good game",
    "gmta": "great minds think alike", "gn": "good night",
    "goat": "greatest of all time", "gr8": "great",
    "hbd": "happy birthday", "ic": "i see", "icq": "i seek you",
    "idc": "i don't care", "idk": "i don't know",
    "ifyp": "i feel your pain", "ilu": "i love you", "ily": "i love you",
    "imho": "in my honest/humble opinion", "imu": "i miss you",
    "imo": "in my opinion", "iow": "in other words", "irl": "in real life",
    "iykyk": "if you know, you know", "jk": "just kidding",
    "kiss": "keep it simple, stupid", "l": "loss", "l8r": "later",
    "ldr": "long distance relationship", "lmk": "let me know",
    "lmao": "laughing my a** off", "lol": "laughing out loud",
    "ltns": "long time no see", "m8": "mate", "mfw": "my face when",
    "mid": "mediocre", "mrw": "my reaction when", "mte": "my thoughts exactly",
    "nvm": "never mind", "nrn": "no reply necessary", "npc": "non-player character",
    "oic": "oh i see", "op": "overpowered", "pita": "pain in the a**",
    "pov": "point of view", "prt": "party", "prw": "parents are watching",
    "rofl": "rolling on the floor laughing",
    "roflol": "rolling on the floor laughing out loud",
    "rotflmao": "rolling on the floor laughing my a** off",
    "rn": "right now", "sk8": "skate", "stats": "your sex and age",
    "sus": "suspicious", "tbh": "to be honest", "tfw": "that feeling when",
    "thx": "thank you", "time": "tears in my eyes",
    "tldr": "too long, didn't read", "tntl": "trying not to laugh",
    "ttfn": "ta-ta for now", "ttyl": "talk to you later",
    "u": "you", "u2": "you too", "u4e": "yours for ever",
    "w": "win", "w8": "wait", "wb": "welcome back",
    "wtf": "what the f**k", "wtg": "way to go",
    "wuf": "where are you from", "wyd": "what you doing",
    "wywh": "wish you were here", "zzz": "sleeping, bored, tired",
}

_HTML_RE   = re.compile(r"<.*?>")
_URL_RE    = re.compile(r"https?://\S+|www\.\S+")
_PUNCT_TBL = str.maketrans("", "", string.punctuation)


# ── Text cleaners ─────────────────────────────────────────────────────────────

def strip_html(text: str) -> str:
    return _HTML_RE.sub("", text) if isinstance(text, str) else text


def remove_urls(text: str) -> str:
    return _URL_RE.sub("", text) if isinstance(text, str) else text


def remove_punctuation(text: str) -> str:
    return text.translate(_PUNCT_TBL) if isinstance(text, str) else text


def expand_slang(text: str) -> str:
    if not isinstance(text, str):
        return text
    return " ".join(SLANG_WORDS.get(w, w) for w in text.split())


def count_emojis(text: str) -> int:
    if not isinstance(text, str):
        return 0
    return sum(1 for ch in text if 0x1F300 <= ord(ch) <= 0x1FAFF)


def clean_text(text: str) -> str:
    """Full text cleaning pipeline."""
    text = str(text).lower()
    text = strip_html(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = expand_slang(text)
    return text


# ── Tabular feature engineering ───────────────────────────────────────────────

def build_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds all engineered columns to a copy of df.
    Works on both train and test DataFrames.
    """
    df = df.copy()

    # ── Binary indicator columns ──────────────────────────────────────────────
    df["race_mentioned"]     = (df["race"]     != "none").astype(int)
    df["religion_mentioned"] = (df["religion"] != "none").astype(int)
    df["gender_mentioned"]   = (df["gender"]   != "none").astype(int)

    # ── Engagement ────────────────────────────────────────────────────────────
    df["engagement"] = (df["upvote"] + df["downvote"]).astype(int)

    # ── Emoticon features ─────────────────────────────────────────────────────
    df["emo1_present"]   = (df["emoticon_1"] > 0).astype(int)
    df["emo1_intensity"] = df["emoticon_1"].clip(upper=4)
    df["emo2_present"]   = (df["emoticon_2"] > 0).astype(int)
    df["emo2_intensity"] = df["emoticon_2"].clip(upper=2)
    df["emo3_present"]   = (df["emoticon_3"] > 0).astype(int)
    df["emo3_intensity"] = df["emoticon_3"].clip(upper=3)

    # ── Disability: bool → int ────────────────────────────────────────────────
    df["disability"] = df["disability"].map({True: 1, False: 0, 1: 1, 0: 0}).fillna(0).astype(int)

    # ── Comment text features ─────────────────────────────────────────────────
    df["comment"] = df["comment"].fillna("")
    df["emoji_count"] = df["comment"].apply(count_emojis)
    df["has_emoji"]   = (df["emoji_count"] > 0).astype(int)

    # Clean text
    df["comment"] = df["comment"].apply(clean_text)

    df["comment_len"] = df["comment"].str.len()

    return df


def drop_raw_columns(df: pd.DataFrame, cols_to_drop: list[str]) -> pd.DataFrame:
    return df.drop(columns=[c for c in cols_to_drop if c in df.columns])
