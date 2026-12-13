import re
import pandas as pd

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)


def normalize_text(text):
    """
    Minimal normalization that preserves code-mixed linguistic cues
    (emojis, hashtags, mentions, slang, punctuation, and controlled elongation).
    Reduces 3+ consecutive identical characters to 2 (e.g. 'boooohoooo' -> 'boohoo').
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_script_profile(text):
    """
    Returns script composition category: 'Latin', 'Indic', 'Code-Mixed (Mixed Script)', or 'Other'.
    """
    if not isinstance(text, str) or not text:
        return "Other"
    has_latin = bool(re.search(r"[A-Za-z]", text))
    has_indic = bool(re.search(r"[\u0600-\u06FF\u0900-\u0DFF\uABC0-\uABFF]", text))
    if has_latin and has_indic:
        return "Mixed-Script"
    if has_indic:
        return "Indic-Script"
    if has_latin:
        return "Roman/Latin"
    return "Other"


def preprocess_dataframe(df, text_col, label_col="label", drop_conflicting_duplicates=True):
    """
    Clean and normalize a DataFrame safely:
    1. Drop missing / blank texts
    2. Normalize text BEFORE deduplication (fixes pre-normalization duplicate miss)
    3. Drop post-normalization empty strings
    4. Remove conflicting-label duplicates (if label_col exists) and deduplicate on normalized text
    """
    df = df.copy()
    df = df.dropna(subset=[text_col])
    df = df[df[text_col].astype(str).str.strip() != ""]

    df[text_col] = df[text_col].astype(str).apply(normalize_text)
    df = df[df[text_col] != ""]

    if drop_conflicting_duplicates and label_col in df.columns:
        label_nunique = df.groupby(text_col)[label_col].transform("nunique")
        df = df[label_nunique == 1]

    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    return df
