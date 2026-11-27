"""Train the shortlisting classifier.

    python -m resume_shortlister.train --data data/pairs.csv --out models/shortlister.joblib

Input CSV columns: ``resume_text``, ``job_description``, ``label`` (1 = shortlisted, 0 = rejected).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from .matcher import FEATURE_NAMES, Shortlister, build_features, heuristic_score, make_vectorizer
from .parser import parse_job_description, parse_resume


def train_from_dataframe(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[Shortlister, Dict]:
    for col in ("resume_text", "job_description", "label"):
        if col not in df.columns:
            raise ValueError(f"Training data needs a '{col}' column (found {list(df.columns)}).")

    resumes = [parse_resume(t) for t in df["resume_text"]]
    job_cache: Dict[str, object] = {}
    jobs = []
    for text in df["job_description"]:
        if text not in job_cache:
            job_cache[text] = parse_job_description(text)
        jobs.append(job_cache[text])
    y = df["label"].astype(int).to_numpy()

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)

    vectorizer = make_vectorizer(min_df=2).fit(
        [resumes[i].clean_text for i in train_idx] + [jobs[i].clean_text for i in train_idx]
    )
    x_train = build_features([jobs[i] for i in train_idx], [resumes[i] for i in train_idx], vectorizer)
    x_test = build_features([jobs[i] for i in test_idx], [resumes[i] for i in test_idx], vectorizer)
    y_train, y_test = y[train_idx], y[test_idx]

    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
    cv_accuracy = float(cross_val_score(model, x_train, y_train, cv=5, scoring="accuracy").mean())
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    baseline = (heuristic_score(x_test) >= 0.5).astype(int)
    metrics = {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "positive_rate": float(y.mean()),
        "cv_accuracy": cv_accuracy,
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_precision": float(precision_score(y_test, pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "rule_based_baseline_accuracy": float(accuracy_score(y_test, baseline)),
        "majority_class_baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
        "feature_importances": {n: float(v) for n, v in zip(FEATURE_NAMES, model.feature_importances_)},
    }
    return Shortlister(vectorizer, model, metrics), metrics


def main(argv: Optional[List[str]] = None) -> Dict:
    p = argparse.ArgumentParser(description="Train the resume shortlisting model")
    p.add_argument("--data", default="data/pairs.csv")
    p.add_argument("--out", default="models/shortlister.joblib")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} labelled (resume, job) pairs from {args.data}")
    shortlister, metrics = train_from_dataframe(df, args.test_size, args.seed)

    out = Path(args.out)
    shortlister.save(out)
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nTrain pairs: {metrics['n_train']}  |  Test pairs: {metrics['n_test']}")
    for key in ("cv_accuracy", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
                "rule_based_baseline_accuracy", "majority_class_baseline_accuracy"):
        print(f"  {key:34s} {metrics[key]:.3f}")
    print("\nFeature importances:")
    for name, value in sorted(metrics["feature_importances"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:20s} {value:.3f}")
    print(f"\nModel saved to {out}")
    return metrics


if __name__ == "__main__":
    main()
