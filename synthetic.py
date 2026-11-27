"""Synthetic resumes and job descriptions for demos, tests and pipeline validation.

IMPORTANT: this is *generated* data. The shortlisting label is produced by a
hidden rule (skill coverage + experience + education + random noise), so
accuracy measured on it validates that the pipeline works - it is NOT evidence
of real-world hiring accuracy. For real results, train on your own labelled
(resume, job description, label) CSV.

    python -m resume_shortlister.synthetic --n_pairs 2000 --out data/pairs.csv --samples_dir samples
"""
from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .skills import SKILL_ALIASES

FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Karthik", "Meera", "Vikram", "Sneha", "Arjun", "Divya",
               "Rahul", "Lakshmi", "Sanjay", "Nisha", "Ishaan", "Kavya", "Emma", "Liam", "Sofia", "Noah",
               "Olivia", "Lucas", "Mia", "Ethan", "Zara", "Daniel", "Hana", "Omar", "Chloe", "Mateo"]
LAST_NAMES = ["Sharma", "Iyer", "Reddy", "Nair", "Patel", "Kumar", "Menon", "Gupta", "Rao", "Singh", "Das",
              "Varma", "Joshi", "Pillai", "Naidu", "Smith", "Johnson", "Garcia", "Brown", "Lee", "Khan",
              "Martin", "Silva", "Novak", "Haddad"]
COMPANIES = ["Nimbus Systems", "BlueOrbit Technologies", "Crestline Solutions", "Quantum Leaf Labs",
             "Northwind Digital", "Silverpine Software", "Helix Infotech", "Brightpath Consulting",
             "Orchid Networks", "Tidewater Analytics", "Lumen Works", "Kestrel Software"]
DOMAINS = ["retail", "banking", "healthcare", "logistics", "e-commerce", "telecom", "insurance", "education"]
FIELDS = ["Computer Science", "Information Technology", "Electronics Engineering", "Statistics", "Mathematics"]
SCHOOLS = ["State Institute of Technology", "Greenfield University", "Riverbend College of Engineering",
           "Lakeview University", "Northern Technical University", "Coastal Institute of Science"]
CITIES = ["Chennai", "Bengaluru", "Hyderabad", "Pune", "Mumbai", "Delhi"]

DEGREES = {
    1: ["Diploma in {f}"],
    2: ["B.Tech in {f}", "Bachelor of Engineering in {f}", "B.Sc in {f}", "Bachelor of Science in {f}"],
    3: ["M.Tech in {f}", "Master of Science in {f}", "M.Sc in {f}", "Master of Business Administration"],
    4: ["Ph.D. in {f}"],
}
JD_EDUCATION = {
    1: "Diploma in Computer Science or a related field",
    2: "Bachelor's degree in Computer Science or a related field",
    3: "Master's degree in a relevant discipline",
}

# Job titles deliberately avoid skill keywords ("Machine Learning Engineer" would add a skill by itself).
ROLE_TITLES = {
    "Data Scientist": "Data Scientist",
    "Machine Learning Engineer": "AI Engineer",
    "NLP Engineer": "Language AI Engineer",
    "Backend Developer": "Backend Developer",
    "Java Developer": "Backend Engineer",
    "Frontend Developer": "Frontend Developer",
    "Full Stack Developer": "Full Stack Developer",
    "DevOps Engineer": "DevOps Engineer",
    "Data Analyst": "Business Analyst",
    "Data Engineer": "Pipeline Engineer",
    "RPA Developer": "Automation Developer",
}

ROLE_PROFILES: Dict[str, Dict[str, List[str]]] = {
    "Data Scientist": {
        "core": ["python", "machine learning", "statistics", "pandas", "numpy", "scikit-learn", "sql", "data visualization"],
        "optional": ["deep learning", "tensorflow", "pytorch", "spark", "natural language processing", "tableau", "git"]},
    "Machine Learning Engineer": {
        "core": ["python", "machine learning", "deep learning", "pytorch", "tensorflow", "docker", "git", "scikit-learn"],
        "optional": ["aws", "kubernetes", "natural language processing", "computer vision", "bert", "transformers", "ci/cd", "airflow"]},
    "NLP Engineer": {
        "core": ["python", "natural language processing", "bert", "transformers", "pytorch", "machine learning", "git"],
        "optional": ["tensorflow", "deep learning", "docker", "aws", "fastapi", "sql"]},
    "Backend Developer": {
        "core": ["python", "django", "flask", "sql", "postgresql", "rest apis", "docker", "git"],
        "optional": ["fastapi", "redis", "aws", "kafka", "mongodb", "unit testing", "kubernetes"]},
    "Java Developer": {
        "core": ["java", "spring boot", "sql", "mysql", "rest apis", "git", "unit testing"],
        "optional": ["docker", "kubernetes", "aws", "kafka", "ci/cd", "redis"]},
    "Frontend Developer": {
        "core": ["javascript", "react", "html", "css", "typescript", "git", "rest apis"],
        "optional": ["angular", "vue", "unit testing", "graphql", "node.js"]},
    "Full Stack Developer": {
        "core": ["javascript", "react", "node.js", "mongodb", "html", "css", "rest apis", "git"],
        "optional": ["typescript", "docker", "aws", "postgresql", "graphql"]},
    "DevOps Engineer": {
        "core": ["docker", "kubernetes", "aws", "terraform", "jenkins", "ci/cd", "linux", "bash"],
        "optional": ["azure", "gcp", "python", "git", "unit testing"]},
    "Data Analyst": {
        "core": ["sql", "excel", "tableau", "power bi", "data analysis", "data visualization", "statistics"],
        "optional": ["python", "pandas", "mysql", "etl"]},
    "Data Engineer": {
        "core": ["python", "sql", "spark", "airflow", "etl", "kafka", "data warehousing", "aws"],
        "optional": ["hadoop", "docker", "postgresql", "git", "mongodb"]},
    "RPA Developer": {
        "core": ["rpa", "uipath", "excel", "sql", "etl", "git"],
        "optional": ["python", "agile", "jira"]},
}
ROLES = list(ROLE_PROFILES)

_SKILL_POOL = list(SKILL_ALIASES)


def _display(alias: str) -> str:
    return alias.upper() if (len(alias) <= 4 or "/" in alias) else alias.title()


def _skill_text(rng: random.Random, skill: str) -> str:
    """Write a skill using a randomly chosen spelling (e.g. 'NLP' or 'Natural Language Processing')."""
    return _display(rng.choice(SKILL_ALIASES[skill]))


def generate_resume(rng: random.Random, role: str, strength: float = 0.8, current_year: Optional[int] = None) -> Dict:
    """Generate one resume text plus its ground truth.

    ``strength`` (0-1) is the share of the role's core skills the candidate has.
    """
    cy = current_year or date.today().year
    profile = ROLE_PROFILES[role]
    title = ROLE_TITLES[role]

    skills = set(rng.sample(profile["core"], max(1, round(len(profile["core"]) * strength))))
    skills |= set(rng.sample(profile["optional"], rng.randint(0, min(4, len(profile["optional"])))))
    others = [s for s in _SKILL_POOL if s not in profile["core"] and s not in profile["optional"]]
    skills |= set(rng.sample(others, rng.randint(0, 3)))
    skill_list = sorted(skills)

    years = rng.choices(range(0, 13), weights=[8, 10, 12, 12, 11, 10, 8, 7, 5, 4, 3, 2, 2])[0]
    edu_level = rng.choices([1, 2, 3, 4], weights=[5, 60, 30, 5])[0]
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    email = f"{name.lower().replace(' ', '.')}{rng.randint(1, 99)}@example.com"
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    domain = rng.choice(DOMAINS)

    # ---- experience: consecutive jobs whose durations add up to `years`
    jobs: List[str] = []
    if years > 0:
        cuts = sorted(rng.sample(range(1, years), k=min(years - 1, rng.randint(0, 2)))) if years > 1 else []
        bounds = [0] + cuts + [years]
        for i in range(len(bounds) - 1):
            start, end = cy - years + bounds[i], cy - years + bounds[i + 1]
            end_text = "Present" if (end == cy and rng.random() < 0.6) else str(end)
            job_title = title if i > 0 else f"Junior {title}"
            first, second = rng.choice(skill_list), rng.choice(skill_list)
            a, b = _skill_text(rng, first), _skill_text(rng, second)
            jobs.append(
                f"{job_title} - {rng.choice(COMPANIES)}, {start} - {end_text}\n"
                f"- Delivered {domain} solutions using {a} and {b}.\n"
                f"- Improved reliability and delivery speed with {_skill_text(rng, rng.choice(skill_list))}."
            )
        jobs.reverse()
    else:
        jobs.append(f"Intern - {rng.choice(COMPANIES)}\n- Built a {domain} project using "
                    f"{_skill_text(rng, rng.choice(skill_list))}.")

    # ---- education
    field = rng.choice(FIELDS)
    grad = cy - years - rng.randint(0, 1)
    edu_lines = [f"{rng.choice(DEGREES[edu_level]).format(f=field)}, {rng.choice(SCHOOLS)}, {grad}"]
    if edu_level >= 3:
        edu_lines.append(f"{rng.choice(DEGREES[2]).format(f=field)}, {rng.choice(SCHOOLS)}, {grad - 2}")

    # ---- summary (explicit years only sometimes, so range-based parsing is exercised)
    top = ", ".join(_skill_text(rng, s) for s in skill_list[:3])
    if years > 0 and rng.random() < 0.6:
        summary = f"{title} with {years} years of experience in {top}."
    else:
        summary = f"{title} passionate about {domain} products. Skilled in {top}."

    upper = rng.random() < 0.5
    h = (lambda s: s.upper()) if upper else (lambda s: s)
    separator = rng.choice([", ", " | ", "; "])
    skills_block = separator.join(_skill_text(rng, s) for s in skill_list)

    text = (
        f"{name}\n{email} | {phone} | {rng.choice(CITIES)}\n\n"
        f"{h('Summary')}\n{summary}\n\n"
        f"{h('Work Experience') if not upper else 'EXPERIENCE'}\n" + "\n\n".join(jobs) + "\n\n"
        f"{h('Education')}\n" + "\n".join(edu_lines) + "\n\n"
        f"{h('Technical Skills') if not upper else 'SKILLS'}\n{skills_block}\n"
    )
    return {"text": text, "skills": skill_list, "years": years, "education_level": edu_level,
            "email": email, "name": name, "role": role, "title": title}


def generate_job(rng: random.Random, role: str) -> Dict:
    profile = ROLE_PROFILES[role]
    title = ROLE_TITLES[role]
    required = rng.sample(profile["core"], rng.randint(4, min(7, len(profile["core"]))))
    required += rng.sample(profile["optional"], rng.randint(0, min(2, len(profile["optional"]))))
    min_years = rng.choice([0, 1, 2, 3, 5, 7])
    edu_level = rng.choice([1, 2, 2, 2, 3])
    split = max(1, len(required) // 2)
    lines = [
        f"{min_years}+ years of experience in a similar role" if min_years else "Freshers are welcome to apply",
        JD_EDUCATION[edu_level],
        "Hands-on knowledge of " + ", ".join(_skill_text(rng, s) for s in required[:split]),
        "Practical work with " + ", ".join(_skill_text(rng, s) for s in required[split:]) if required[split:] else
        "Ability to learn quickly and work in a team",
    ]
    text = (
        f"{title}\n\nAbout the role\nWe are hiring a {title} to build reliable products for "
        f"{rng.choice(DOMAINS)} teams.\n\nRequirements\n" + "\n".join(f"- {ln}" for ln in lines) + "\n"
    )
    return {"text": text, "title": title, "role": role, "required_skills": sorted(set(required)),
            "min_years": min_years, "education_level": edu_level}


def label_pair(rng: random.Random, resume: Dict, job: Dict) -> int:
    """Hidden shortlisting rule: skill coverage dominates, experience/education help, noise blurs the edge."""
    required, have = set(job["required_skills"]), set(resume["skills"])
    coverage = len(required & have) / len(required)
    gap = max(0, job["min_years"] - resume["years"])
    latent = (
        3.2 * coverage
        + (0.6 if gap == 0 else -0.25 * min(gap, 4))
        + (0.3 if resume["education_level"] >= job["education_level"] else -0.3)
        + rng.gauss(0, 0.45)
    )
    return int(latent >= 2.4)


def generate_pairs(n_pairs: int = 2000, seed: int = 42, current_year: Optional[int] = None) -> pd.DataFrame:
    rng = random.Random(seed)
    jobs = [generate_job(rng, role) for role in ROLES for _ in range(4)]
    rows = []
    for i in range(n_pairs):
        job_idx = rng.randrange(len(jobs))
        job = jobs[job_idx]
        role = job["role"] if rng.random() < 0.45 else rng.choice(ROLES)
        resume = generate_resume(rng, role, strength=rng.uniform(0.4, 1.0), current_year=current_year)
        rows.append(
            {
                "resume_id": f"R{i:05d}",
                "resume_text": resume["text"],
                "job_id": f"J{job_idx:03d}",
                "job_description": job["text"],
                "label": label_pair(rng, resume, job),
                "candidate_role": role,
                "job_role": job["role"],
            }
        )
    return pd.DataFrame(rows)


def write_samples(out_dir: Path, seed: int = 7, current_year: Optional[int] = None) -> None:
    """Write a job description and 9 varied resumes for the demo app."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    (out_dir / "resumes").mkdir(parents=True, exist_ok=True)
    job = generate_job(rng, "Data Scientist")
    (out_dir / "job_description.txt").write_text(job["text"])
    plan = [("Data Scientist", 0.95), ("Data Scientist", 0.8), ("Data Scientist", 0.6),
            ("Data Analyst", 0.9), ("Machine Learning Engineer", 0.8), ("NLP Engineer", 0.7),
            ("Backend Developer", 0.9), ("Frontend Developer", 0.9), ("DevOps Engineer", 0.8)]
    for i, (role, strength) in enumerate(plan, start=1):
        resume = generate_resume(rng, role, strength, current_year)
        (out_dir / "resumes" / f"resume_{i:02d}.txt").write_text(resume["text"])


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic resume/job data")
    p.add_argument("--n_pairs", type=int, default=2000)
    p.add_argument("--out", default="data/pairs.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples_dir", default=None, help="also write demo resumes + a job description here")
    args = p.parse_args(argv)

    df = generate_pairs(args.n_pairs, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} pairs ({df['resume_id'].nunique()} unique resumes) to {out}; "
          f"{df['label'].mean():.0%} labelled 'shortlist'")
    if args.samples_dir:
        write_samples(Path(args.samples_dir))
        print(f"Wrote demo samples to {args.samples_dir}/")


if __name__ == "__main__":
    main()
