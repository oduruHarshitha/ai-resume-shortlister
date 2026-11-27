import pandas as pd
import pytest

from resume_shortlister.matcher import FEATURE_NAMES, Shortlister
from resume_shortlister.parser import parse_resume
from resume_shortlister.synthetic import generate_pairs
from resume_shortlister.train import train_from_dataframe

JD = """Data Scientist

Requirements
- 3+ years of experience in a similar role
- Bachelor's degree in Computer Science
- Hands-on knowledge of Python, Machine Learning, Pandas, SQL
"""

STRONG = """Asha Rao
asha.rao@example.com | +91 98765 43210

EXPERIENCE
Data Scientist - Nimbus Systems, 2019 - Present
- Built Machine Learning models with Python, Pandas and SQL.

EDUCATION
B.Tech in Computer Science, Greenfield University, 2018

SKILLS
Python, Machine Learning, Pandas, SQL, Scikit-Learn
"""

WEAK = """Ravi Menon
ravi.menon@example.com | +91 91234 56789

EXPERIENCE
Frontend Developer - Crestline Solutions, 2025 - Present
- Built interfaces with React and CSS.

EDUCATION
Diploma in Information Technology, Lakeview University, 2024

SKILLS
JavaScript, React, HTML, CSS
"""


def test_rule_based_ranking_without_a_model():
    ranking = Shortlister().rank(JD, [parse_resume(WEAK, 2026), parse_resume(STRONG, 2026)])
    assert ranking.loc[0, "candidate"] == "Asha Rao"
    assert ranking.loc[0, "score"] > ranking.loc[1, "score"]
    assert "python" in ranking.loc[0, "matched_skills"]
    assert "python" in ranking.loc[1, "missing_skills"]
    assert list(ranking["rank"]) == [1, 2]


@pytest.fixture(scope="module")
def trained():
    return train_from_dataframe(generate_pairs(600, seed=3, current_year=2026))


def test_trained_model_beats_majority_baseline(trained):
    _, metrics = trained
    assert metrics["test_accuracy"] > metrics["majority_class_baseline_accuracy"]
    assert metrics["test_roc_auc"] > 0.85
    assert set(metrics["feature_importances"]) == set(FEATURE_NAMES)


def test_trained_model_ranks_and_round_trips(trained, tmp_path):
    shortlister, _ = trained
    path = tmp_path / "model.joblib"
    shortlister.save(path)
    loaded = Shortlister.load(path)
    assert loaded.is_trained
    ranking = loaded.rank(JD, [parse_resume(WEAK, 2026), parse_resume(STRONG, 2026)], threshold=0.5)
    assert ranking.loc[0, "candidate"] == "Asha Rao"
    assert ranking["score"].between(0, 1).all()


def test_empty_candidate_list():
    assert Shortlister().rank(JD, []).empty
