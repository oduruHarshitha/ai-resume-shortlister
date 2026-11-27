"""Skill lexicon and skill extraction.

Each canonical skill maps to the spellings (aliases) that people actually write,
so "NLP", "natural language processing" and "Natural Language Processing" all
resolve to the same skill. Matching is case-insensitive and respects word
boundaries ("java" does not match inside "javascript", "git" not in "github").
"""
from __future__ import annotations

import re
from typing import Dict, List

SKILL_ALIASES: Dict[str, List[str]] = {
    # languages
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript"],
    "c++": ["c++"],
    "c#": ["c#"],
    "r programming": ["r programming"],
    "sql": ["sql"],
    "bash": ["bash", "shell scripting"],
    # web
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular"],
    "vue": ["vue", "vue.js", "vuejs"],
    "node.js": ["node.js", "nodejs", "node js"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring boot": ["spring boot", "springboot"],
    "rest apis": ["rest api", "rest apis", "restful", "restful apis"],
    "graphql": ["graphql"],
    # data / ML
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "natural language processing": ["natural language processing", "nlp"],
    "computer vision": ["computer vision"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "keras": ["keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "bert": ["bert"],
    "transformers": ["transformers", "hugging face", "huggingface"],
    "statistics": ["statistics", "statistical modeling"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "data visualisation"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "microsoft excel", "ms excel"],
    # data engineering
    "spark": ["spark", "pyspark", "apache spark"],
    "hadoop": ["hadoop"],
    "airflow": ["airflow", "apache airflow"],
    "kafka": ["kafka"],
    "etl": ["etl"],
    "data warehousing": ["data warehouse", "data warehousing"],
    # databases
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo db"],
    "redis": ["redis"],
    # cloud / devops
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "terraform": ["terraform"],
    "jenkins": ["jenkins"],
    "ci/cd": ["ci/cd", "cicd", "ci cd"],
    "git": ["git"],
    "linux": ["linux"],
    # process / automation
    "agile": ["agile"],
    "scrum": ["scrum"],
    "jira": ["jira"],
    "unit testing": ["unit testing", "pytest", "junit"],
    "rpa": ["rpa", "robotic process automation"],
    "uipath": ["uipath"],
}

_PATTERNS = {
    skill: re.compile(
        r"(?<![A-Za-z0-9+#])(?:"
        + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
        + r")(?![A-Za-z0-9+#])",
        re.IGNORECASE,
    )
    for skill, aliases in SKILL_ALIASES.items()
}


def extract_skills(text: str) -> List[str]:
    """Return the sorted list of canonical skills mentioned in ``text``."""
    return sorted(skill for skill, pattern in _PATTERNS.items() if pattern.search(text))
