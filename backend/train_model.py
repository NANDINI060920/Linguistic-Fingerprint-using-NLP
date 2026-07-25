"""
train_model.py
---------------
Builds the authorship-attribution model from the sample texts in data/.

Run this once (and again any time you add/change data) before starting
the Flask app:

    python train_model.py

It saves two files that app.py loads at request time:
    model.pkl        -> trained sklearn Pipeline
    dataset_stats.pkl -> mean/std of each stylometric feature, used to
                         render the "fingerprint" visualization on the
                         frontend relative to the training population.
"""

import os
import glob
import joblib
import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from feature_extraction import StyloTransformer, TextSelector, stylometric_features

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_dataset():
    texts, labels = [], []
    authors = sorted(
        d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    for author in authors:
        files = sorted(glob.glob(os.path.join(DATA_DIR, author, "*.txt")))
        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                texts.append(content)
                labels.append(author)
    return texts, labels, authors


def build_pipeline():
    return Pipeline([
        ("features", FeatureUnion([
            ("char_tfidf", Pipeline([
                ("select", TextSelector()),
                ("tfidf", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4),
                    min_df=2, max_features=3000, sublinear_tf=True,
                )),
            ])),
            ("stylometry", Pipeline([
                ("select", TextSelector()),
                ("stylo", StyloTransformer()),
            ])),
        ])),
        ("clf", LogisticRegression(max_iter=2000, C=3.0)),
    ])


def main():
    texts, labels, authors = load_dataset()
    print(f"Loaded {len(texts)} samples across {len(authors)} authors: {authors}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nHeld-out accuracy: {acc:.2%}\n")
    print(classification_report(y_test, preds))

    # Refit on ALL data for the final deployed model (small-data mini-project
    # setting: we want the demo to have the best possible model, and we've
    # already reported honest held-out accuracy above).
    final_pipeline = build_pipeline()
    final_pipeline.fit(texts, labels)

    # Precompute population mean/std for each stylometric feature so the
    # frontend can render the fingerprint diagram relative to "typical"
    # values in the training set (z-scores), rather than raw numbers.
    all_feats = [stylometric_features(t) for t in texts]
    feature_names = sorted(all_feats[0].keys())
    matrix = np.array([[f[n] for n in feature_names] for f in all_feats])
    stats = {
        "feature_names": feature_names,
        "mean": matrix.mean(axis=0),
        "std": matrix.std(axis=0) + 1e-6,
    }

    out_dir = os.path.dirname(__file__)
    joblib.dump(final_pipeline, os.path.join(out_dir, "model.pkl"))
    joblib.dump(stats, os.path.join(out_dir, "dataset_stats.pkl"))
    joblib.dump(authors, os.path.join(out_dir, "authors.pkl"))
    print(f"\nSaved model.pkl, dataset_stats.pkl, authors.pkl to {out_dir}")


if __name__ == "__main__":
    main()
