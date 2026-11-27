"""Text preprocessing: cleaning and tokenisation for TF-IDF."""
from __future__ import annotations

import re
from typing import List

STOPWORDS = set(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its itself just me more most my myself no nor
    not now of off on once only or other our ours out over own same she should so some such than that the
    their theirs them then there these they this those through to too under until up very was we were what
    when where which while who whom why will with would you your yours""".split()
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*")


def tokenize(text: str) -> List[str]:
    """Lower-case, strip URLs/e-mails, drop stop-words and bare numbers."""
    text = _EMAIL_RE.sub(" ", _URL_RE.sub(" ", text.lower()))
    tokens = []
    for tok in _TOKEN_RE.findall(text):
        tok = tok.strip(".-/")
        if len(tok) < 2 or tok in STOPWORDS or tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


def clean_text(text: str) -> str:
    """Normalised text used as input for the TF-IDF vectoriser."""
    return " ".join(tokenize(text))
