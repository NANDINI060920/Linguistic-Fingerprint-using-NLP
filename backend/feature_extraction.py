"""
feature_extraction.py
----------------------
Turns raw text into the numeric "fingerprint" used by the classifier.

Two families of features are combined:
1. Stylometric features (hand-crafted): sentence rhythm, vocabulary
   richness, punctuation habits, function-word usage. These are the
   features that are also shown to the user in the UI, since they are
   interpretable ("this text uses long sentences", "few contractions", etc).
2. Character n-gram TF-IDF (handled separately in train_model.py / app.py
   via sklearn's TfidfVectorizer) which captures subtle spelling/style
   patterns that are hard to name but easy for a model to use.

No external downloads (e.g. nltk corpora) are required — everything here
is plain Python + regex, so it runs offline out of the box.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# A small, fixed list of common function words. Frequency of these words
# is one of the most reliable classic stylometry signals, because authors
# rarely control their use of "the", "and", "of" etc. consciously.
FUNCTION_WORDS = [
    "the", "and", "of", "to", "a", "in", "that", "it", "is", "was",
    "i", "he", "she", "you", "but", "for", "on", "with", "as", "his",
    "her", "not", "at", "by", "this", "had", "which", "or", "were", "we",
]

SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")
WORD_RE = re.compile(r"[A-Za-z']+")


def _sentences(text):
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return parts if parts else [text.strip()]


def _words(text):
    return WORD_RE.findall(text.lower())


def stylometric_features(text: str) -> dict:
    """Compute a dictionary of named, human-readable stylometric features."""
    words = _words(text)
    sentences = _sentences(text)
    n_words = max(len(words), 1)
    n_sentences = max(len(sentences), 1)

    word_lengths = [len(w) for w in words] or [0]
    sent_lengths = [len(_words(s)) for s in sentences] or [0]

    unique_words = set(words)
    ttr = len(unique_words) / n_words  # type-token ratio (vocabulary richness)

    punctuation_counts = {
        "comma": text.count(","),
        "semicolon": text.count(";"),
        "exclamation": text.count("!"),
        "question": text.count("?"),
        "dash": text.count("-") + text.count("\u2014"),
    }
    # normalize punctuation to "per 100 words" so length doesn't dominate
    punct_per_100 = {k: (v / n_words) * 100 for k, v in punctuation_counts.items()}

    contractions = len(re.findall(r"\b\w+'(?:t|re|ve|ll|d|s|m)\b", text.lower()))
    contractions_per_100 = (contractions / n_words) * 100

    fw_freq = {}
    for fw in FUNCTION_WORDS:
        count = sum(1 for w in words if w == fw)
        fw_freq[f"fw_{fw}"] = (count / n_words) * 100

    features = {
        "avg_sentence_length": float(np.mean(sent_lengths)),
        "sentence_length_std": float(np.std(sent_lengths)),
        "avg_word_length": float(np.mean(word_lengths)),
        "vocabulary_richness": float(ttr),
        "contractions_per_100_words": float(contractions_per_100),
        **{f"punct_{k}_per_100": float(v) for k, v in punct_per_100.items()},
        **fw_freq,
    }
    return features


# Ordered list of the "headline" features shown to the user in the UI
# (the full function-word vector is used by the model but is too granular
# to display nicely).
DISPLAY_FEATURES = [
    "avg_sentence_length",
    "avg_word_length",
    "vocabulary_richness",
    "contractions_per_100_words",
    "punct_comma_per_100",
    "punct_exclamation_per_100",
]


class TextSelector(BaseEstimator, TransformerMixin):
    """Pass raw text straight through unchanged. Exists so a FeatureUnion
    can have multiple branches (TF-IDF, stylometry) that each start from
    the same raw text input. Lives here (not in train_model.py) so that
    joblib can always resolve this class by the same import path, whether
    the pipeline is unpickled from train_model.py or app.py."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class StyloTransformer(BaseEstimator, TransformerMixin):
    """sklearn-compatible transformer: text -> numeric stylometric vector."""

    def __init__(self):
        self.feature_names_ = None

    def fit(self, X, y=None):
        sample = stylometric_features(X[0]) if len(X) else {}
        self.feature_names_ = sorted(sample.keys())
        return self

    def transform(self, X):
        if self.feature_names_ is None:
            self.fit(X)
        rows = []
        for text in X:
            feats = stylometric_features(text)
            rows.append([feats.get(name, 0.0) for name in self.feature_names_])
        return np.array(rows, dtype=float)
