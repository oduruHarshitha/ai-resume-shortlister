import random

from resume_shortlister.parser import (
    parse_job_description,
    parse_resume,
    split_sections,
    years_from_ranges,
)
from resume_shortlister.skills import SKILL_ALIASES, extract_skills
from resume_shortlister.synthetic import ROLES, ROLE_PROFILES, generate_job, generate_resume

YEAR = 2026


def test_role_profiles_only_use_known_skills():
    used = {s for p in ROLE_PROFILES.values() for k in ("core", "optional") for s in p[k]}
    assert used <= set(SKILL_ALIASES)


def test_skill_aliases_and_word_boundaries():
    assert extract_skills("Worked with NLP and Sklearn") == ["natural language processing", "scikit-learn"]
    assert "java" not in extract_skills("Strong JavaScript skills")
    assert "git" not in extract_skills("Active on GitHub")
    assert extract_skills("C++ and C# developer") == ["c#", "c++"]


def test_split_sections():
    sections = split_sections("Jane Doe\n\nEXPERIENCE\nAcme 2020 - 2022\n\nEducation:\nB.Tech")
    assert "Acme" in sections["experience"] and "B.Tech" in sections["education"]


def test_year_ranges_merge_overlaps_and_present():
    assert years_from_ranges("2018 - 2020\n2019 - 2022", YEAR) == 4
    assert years_from_ranges("2023 - Present", YEAR) == 3
    assert years_from_ranges("Jan 2020 - Mar 2022", YEAR) == 2


def test_education_does_not_confuse_ms_excel_with_masters():
    text = "SKILLS\nMS Excel, SQL\n\nEDUCATION\nB.Tech in Computer Science, 2020"
    assert parse_resume(text, YEAR).education_level == 2


def test_job_description_parsing():
    job = parse_job_description(
        "Data Scientist\n- 3+ years of experience\n- Bachelor's degree\n- Python, SQL and NLP"
    )
    assert job.min_years == 3 and job.education_level == 2
    assert job.skills == ["natural language processing", "python", "sql"]


def test_parsing_accuracy_against_ground_truth():
    """The parser must recover the facts the synthetic generator wrote into each resume."""
    rng = random.Random(0)
    n, skill_f1, years_ok, edu_ok, email_ok, name_ok = 300, 0.0, 0, 0, 0, 0
    for _ in range(n):
        truth = generate_resume(rng, rng.choice(ROLES), rng.uniform(0.4, 1.0), current_year=YEAR)
        parsed = parse_resume(truth["text"], current_year=YEAR)
        t, p = set(truth["skills"]), set(parsed.skills)
        tp = len(t & p)
        precision, recall = tp / len(p) if p else 0, tp / len(t)
        skill_f1 += 2 * precision * recall / (precision + recall) if tp else 0
        years_ok += abs(parsed.years_experience - truth["years"]) <= 1
        edu_ok += parsed.education_level == truth["education_level"]
        email_ok += parsed.email == truth["email"]
        name_ok += parsed.name == truth["name"]
    assert skill_f1 / n >= 0.97
    assert years_ok / n >= 0.97
    assert edu_ok / n >= 0.97
    assert email_ok / n == 1.0
    assert name_ok / n >= 0.97


def test_generated_job_is_parsed_back():
    rng = random.Random(1)
    for role in ROLES:
        job = generate_job(rng, role)
        parsed = parse_job_description(job["text"])
        assert parsed.min_years == job["min_years"]
        assert parsed.education_level == job["education_level"]
        assert set(job["required_skills"]) <= set(parsed.skills)
