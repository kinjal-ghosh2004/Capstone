# Harmonized label mappings grounded in original dataset schemas.
# IMPORTANT:
# - IndicSentiment only contains Positive and Negative (0 Neutral samples).
#   3-class mapping is retained ONLY for datasets that define Neutral (e.g. GLUECoS).
# - Dravidian 'not-Kannada', 'not-malayalam', 'not-Tamil' mean "not in intended language",
#   NOT "Non-Offensive", and MUST NOT be mapped to 0. They return None so loaders filter them out.

SENTIMENT_LABELS_2 = ["Positive", "Negative"]
SENTIMENT_LABELS_3 = ["Positive", "Negative", "Neutral"]
HATE_LABELS = ["Non-Offensive", "Offensive/Hate"]

sentiment_mapping = {
    "positive": 0,
    "pos": 0,
    "negative": 1,
    "neg": 1,
    "neutral": 2,
    "neu": 2,
    "none": 2,
}

hate_mapping = {
    # Non-offensive / Non-hate class: 0
    "not_offensive": 0,
    "non-antireligion": 0,
    "not": 0,

    # Offensive / Hate class: 1
    "offensive_targeted_insult_group": 1,
    "offensive_targeted_insult_individual": 1,
    "offensive_targeted_insult_other": 1,
    "offensive_untargetede": 1,
    "offensive_untargeted": 1,
    "antireligion": 1,
    "off": 1,
}

# Explicit non-target-language tags in Dravidian datasets (excluded from offensive/non-offensive)
EXCLUDED_NON_TARGET_LANGUAGE_LABELS = {
    "not-kannada",
    "not-malayalam",
    "not-tamil",
}


def map_sentiment(label):
    if not isinstance(label, str):
        return None
    l = label.strip().lower()
    return sentiment_mapping.get(l, None)


def map_hate(label):
    if not isinstance(label, str):
        return None
    l = label.strip().lower()
    if l in EXCLUDED_NON_TARGET_LANGUAGE_LABELS:
        return None
    return hate_mapping.get(l, None)
