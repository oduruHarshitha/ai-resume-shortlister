"""AI Resume Shortlister: parse resumes and rank them against a job description."""

from .files import extract_text
from .matcher import Shortlister
from .parser import parse_job_description, parse_resume

__version__ = "1.0.0"
__all__ = ["Shortlister", "extract_text", "parse_job_description", "parse_resume"]
