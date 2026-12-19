"""Text helpers shared by chunking, search and scoring."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[.:][0-9]+)*")
_COMMON_WORDS = """
a about after all am an and any are as at be been before by can could did do does during for
from get had has have how i if in into is it its just may me more must my no not of on only or
our out own should so than that the their them then there these they this to up us was we were
what when where which who whom why will with would you your
"""
_STOPWORDS = frozenset(_COMMON_WORDS.split())


def tokenize(text: str) -> list[str]:
    """Lower-cased words without stopwords. Numbers such as `1.2` and `14:00` stay whole."""
    return [word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


def count_tokens(text: str) -> int:
    """A rough model-token count (about four characters each). Enough to size chunks."""
    return max(1, len(text) // 4)


def normalize(text: str) -> str:
    """Lower-cased text with single spaces, for comparing facts with answers."""
    return " ".join(text.lower().split())


def contains_term(text: str, term: str) -> bool:
    """True when every word of `term` starts some word of `text` (`repair` finds `repairs`)."""
    words = tokenize(text)
    return all(any(word.startswith(part) for word in words) for part in tokenize(term))
