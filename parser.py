"""Turn unstructured resume / job-description text into structured records.

``parse_resume`` extracts: name, e-mail, phone, skills, years of experience and
highest education level. ``parse_job_description`` extracts the required skills,
minimum years of experience and minimum education level.

The parser is rule-based and deliberately transparent, so every field can be
traced back to the text it came from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Dict, List, Optional, Set, Tuple

from .preprocess import clean_text
from .skills import extract_skills

EDUCATION_LABELS = {0: "Not specified", 1: "Diploma", 2: "Bachelor's", 3: "Master's", 4: "PhD"}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d\s().-]{8,}\d)(?!\d)")

# ----------------------------------------------------------------- sections --
_SECTION_ALIASES = {
    "experience": ["experience", "work experience", "professional experience",
                   "employment history", "employment", "work history"],
    "education": ["education", "academic background", "academics", "education and training"],
    "skills": ["skills", "technical skills", "key skills", "core competencies", "skills and tools"],
    "summary": ["summary", "professional summary", "profile", "objective", "about me",
                "career objective"],
    "projects": ["projects", "academic projects", "personal projects"],
    "certifications": ["certifications", "certificates", "licenses"],
}
_HEADING_LOOKUP = {alias: sec for sec, aliases in _SECTION_ALIASES.items() for alias in aliases}


def split_sections(text: str) -> Dict[str, str]:
    """Split a resume into sections using heading lines such as 'EXPERIENCE'."""
    sections: Dict[str, List[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        stripped = line.strip()
        key = re.sub(r"^[#*\-\s]+", "", re.sub(r"[:\-–_*#=\s]+$", "", stripped)).lower()
        if stripped and len(stripped) <= 40 and key in _HEADING_LOOKUP:
            current = _HEADING_LOOKUP[key]
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


# ---------------------------------------------------------------- education --
_EDU_WORDS: List[Tuple[int, re.Pattern]] = [
    (4, re.compile(r"\b(?:ph\.?\s?d|doctorate|doctoral)\b", re.I)),
    (3, re.compile(r"\b(?:masters?|m\.?sc|m\.?tech|m\.?eng|mba|mca)\b", re.I)),
    (2, re.compile(r"\b(?:bachelors?|b\.?sc|b\.?tech|b\.?eng|bca|undergraduate degree)\b", re.I)),
    (1, re.compile(r"\b(?:diploma|associate degree)\b", re.I)),
]
# Upper-case dotted abbreviations only ("MS Excel" must not count as a Master's).
_EDU_ABBR: List[Tuple[int, re.Pattern]] = [
    (3, re.compile(r"(?<![A-Za-z])(?:M\.E|M\.S)(?![A-Za-z])")),
    (2, re.compile(r"(?<![A-Za-z])(?:B\.E|B\.S|B\.A)(?![A-Za-z])")),
]


def detect_education_levels(text: str) -> Set[int]:
    levels = set()
    for level, pattern in _EDU_WORDS + _EDU_ABBR:
        if pattern.search(text):
            levels.add(level)
    return levels


# --------------------------------------------------------------- experience --
_EXPLICIT_YEARS = [
    re.compile(r"(\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?)\b[^.\n]{0,40}?experience", re.I),
    re.compile(r"experience[^.\n]{0,25}?(\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?)\b", re.I),
]
_RANGE_RE = re.compile(
    r"((?:19|20)\d{2})\s*(?:-|–|—|to)\s*(?:[A-Za-z]{3,9}\.?\s+)?"
    r"((?:19|20)\d{2}|present|current|now|till date)",
    re.I,
)


def explicit_years(text: str) -> List[int]:
    found = []
    for pattern in _EXPLICIT_YEARS:
        found += [int(m.group(1)) for m in pattern.finditer(text)]
    return found


def years_from_ranges(text: str, current_year: int) -> int:
    """Sum the length of all 'YYYY - YYYY / Present' ranges (overlaps merged)."""
    intervals = []
    for m in _RANGE_RE.finditer(text):
        start = int(m.group(1))
        raw_end = m.group(2).lower()
        end = int(raw_end) if raw_end[0].isdigit() else current_year
        end = min(end, current_year)
        if start <= end:
            intervals.append((start, end))
    intervals.sort()
    total, cur_start, cur_end = 0, None, None
    for start, end in intervals:
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


# ------------------------------------------------------------------ records --
@dataclass
class ParsedResume:
    name: str
    email: str
    phone: str
    skills: List[str]
    years_experience: float
    education_level: int
    text: str = field(repr=False, default="")
    clean_text: str = field(repr=False, default="")

    @property
    def education(self) -> str:
        return EDUCATION_LABELS[self.education_level]

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("text"), d.pop("clean_text")
        d["education"] = self.education
        return d


@dataclass
class ParsedJob:
    title: str
    skills: List[str]
    min_years: float
    education_level: int
    text: str = field(repr=False, default="")
    clean_text: str = field(repr=False, default="")

    @property
    def education(self) -> str:
        return EDUCATION_LABELS[self.education_level]

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("text"), d.pop("clean_text")
        d["education"] = self.education
        return d


def _extract_name(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        words = s.split()
        if (
            re.fullmatch(r"[A-Za-z][A-Za-z.'\- ]{2,40}", s)
            and 2 <= len(words) <= 4
            and s.lower() not in _HEADING_LOOKUP
        ):
            return s.title() if s.isupper() else s
        return "Unknown"  # only the first non-empty line can be the name
    return "Unknown"


def _extract_phone(text: str) -> str:
    for m in PHONE_RE.finditer(text[:800]):
        digits = re.sub(r"\D", "", m.group(1))
        if 10 <= len(digits) <= 13:
            return m.group(1).strip()
    return ""


def parse_resume(text: str, current_year: Optional[int] = None) -> ParsedResume:
    current_year = current_year or date.today().year
    sections = split_sections(text)

    email_match = EMAIL_RE.search(text)

    experience_text = sections.get("experience", "")
    explicit = explicit_years(text)
    from_ranges = years_from_ranges(experience_text, current_year) if experience_text else 0
    years = float(max(explicit + [from_ranges])) if (explicit or from_ranges) else 0.0

    education_text = sections.get("education", "")
    levels = detect_education_levels(education_text) or detect_education_levels(text)

    return ParsedResume(
        name=_extract_name(text),
        email=email_match.group(0) if email_match else "",
        phone=_extract_phone(text),
        skills=extract_skills(text),
        years_experience=years,
        education_level=max(levels) if levels else 0,
        text=text,
        clean_text=clean_text(text),
    )


def parse_job_description(text: str) -> ParsedJob:
    title = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Job")
    years = explicit_years(text)
    levels = detect_education_levels(text)
    return ParsedJob(
        title=title,
        skills=extract_skills(text),
        min_years=float(max(years)) if years else 0.0,
        education_level=min(levels) if levels else 0,  # lowest acceptable level
        text=text,
        clean_text=clean_text(text),
    )
