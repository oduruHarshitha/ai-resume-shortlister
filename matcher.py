"""Match resumes against a job description and rank them.

For every (resume, job) pair we compute nine features:

* ``tfidf_similarity``  - cosine similarity of the TF-IDF vectors (overall wording overlap)
* ``skill_coverage``    - share of the job's required skills the candidate has
* ``skill_jaccard``     - skill overlap relative to the union of both skill sets
* ``matched_skills`` / ``resume_skills`` - counts (log scaled)
* ``experience_gap`` / ``experience_ok``  - years of experience vs. the requirement
* ``education_gap`` / ``education_ok``    - education level vs. the requirement

A trained classifier turns these into a *shortlist probability*. Without a
trained model the same features are combined by a transparent weighted formula.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .parser import ParsedJob, ParsedResume, parse_job_description

FEATURE_NAMES = [
    "tfidf_similarity",
    "skill_coverage",
    "skill_jaccard",
    "matched_skills",
    "resume_skills",
    "experience_gap",
    "experience_ok",
    "education_gap",
    "education_ok",
]


def make_vectorizer(min_df: int = 1) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True, max_features=20000)


def build_features(
    jobs: Sequence[ParsedJob], resumes: Sequence[ParsedResume], vectorizer: TfidfVectorizer
) -> pd.DataFrame:
    """Feature matrix for aligned lists of jobs and resumes (row i = jobs[i] vs resumes[i])."""
    job_matrix = vectorizer.transform([j.clean_text for j in jobs])
    resume_matrix = vectorizer.transform([r.clean_text for r in resumes])
    similarity = np.asarray(job_matrix.multiply(resume_matrix).sum(axis=1)).ravel()

    rows = []
    for sim, job, resume in zip(similarity, jobs, resumes):
        required, have = set(job.skills), set(resume.skills)
        matched, union = required & have, required | have
        rows.append(
            [
                float(sim),
                len(matched) / len(required) if required else 0.0,
                len(matched) / len(union) if union else 0.0,
                float(np.log1p(len(matched))),
                float(np.log1p(len(have))),
                float(np.clip((resume.years_experience - job.min_years) / 10.0, -1.0, 1.0)),
                1.0 if resume.years_experience >= job.min_years else 0.0,
                (resume.education_level - job.education_level) / 4.0,
                1.0 if resume.education_level >= job.education_level else 0.0,
            ]
        )
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def heuristic_score(features: pd.DataFrame) -> np.ndarray:
    """Transparent fallback score in [0, 1] used when no model has been trained."""
    tfidf = np.clip(features["tfidf_similarity"] / 0.35, 0, 1)
    exp = np.where(features["experience_ok"] == 1, 1.0, np.clip(1 + 2.5 * features["experience_gap"], 0, 1))
    edu = np.where(features["education_ok"] == 1, 1.0, np.clip(1 + 2.0 * features["education_gap"], 0, 1))
    return (0.5 * features["skill_coverage"] + 0.2 * tfidf + 0.2 * exp + 0.1 * edu).to_numpy()


class Shortlister:
    """Ranks parsed resumes for a job description."""

    def __init__(self, vectorizer: Optional[TfidfVectorizer] = None, model=None, metrics: Optional[dict] = None):
        self.vectorizer = vectorizer
        self.model = model
        self.metrics = metrics or {}

    @property
    def is_trained(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if self.is_trained:
            return self.model.predict_proba(features[FEATURE_NAMES])[:, 1]
        return heuristic_score(features)

    def rank(
        self,
        job: Union[str, ParsedJob],
        resumes: Sequence[ParsedResume],
        labels: Optional[Sequence[str]] = None,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        job = parse_job_description(job) if isinstance(job, str) else job
        if not resumes:
            return pd.DataFrame()

        vectorizer = self.vectorizer
        if vectorizer is None:  # no trained vectorizer: fit on the documents at hand
            vectorizer = make_vectorizer().fit([job.clean_text] + [r.clean_text for r in resumes])

        features = build_features([job] * len(resumes), resumes, vectorizer)
        scores = self.score(features)

        rows = []
        for i, resume in enumerate(resumes):
            required, have = set(job.skills), set(resume.skills)
            rows.append(
                {
                    "candidate": labels[i] if labels else resume.name,
                    "score": float(scores[i]),
                    "shortlisted": bool(scores[i] >= threshold),
                    "skill_match": float(features.loc[i, "skill_coverage"]),
                    "tfidf_similarity": float(features.loc[i, "tfidf_similarity"]),
                    "years_experience": resume.years_experience,
                    "education": resume.education,
                    "matched_skills": ", ".join(sorted(required & have)),
                    "missing_skills": ", ".join(sorted(required - have)),
                    "email": resume.email,
                    "phone": resume.phone,
                }
            )
        df = pd.DataFrame(rows).sort_values(["score", "skill_match"], ascending=False).reset_index(drop=True)
        df.insert(0, "rank", df.index + 1)
        return df

    # ------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model, "metrics": self.metrics}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Shortlister":
        blob = joblib.load(path)
        return cls(blob["vectorizer"], blob["model"], blob.get("metrics"))
