"""Recognizing passages that say the same thing twice."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from agentic_rag.domain import Chunk, SearchHit

_NUMBER_WORDS = """
one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand
half double twice once first second third every
"""
_DECISIVE = frozenset(_NUMBER_WORDS.split()) | {"no", "not", "never", "without", "only", "except"}


def without_copies(
    hits: Sequence[SearchHit], *, similarity: float = 0.8
) -> tuple[list[SearchHit], list[SearchHit]]:
    """Returns the hits to keep and the ones that only repeat them.

    Of two copies, the newer one stays, in the better place of the two.
    """
    kept: list[SearchHit] = []
    dropped: list[SearchHit] = []
    for hit in hits:
        twin = next((i for i, k in enumerate(kept) if _same(k.chunk, hit.chunk, similarity)), None)
        if twin is None:
            kept.append(hit)
        elif _age(hit.chunk) > _age(kept[twin].chunk):
            dropped.append(kept[twin])
            kept[twin] = SearchHit(hit.chunk, kept[twin].score)
        else:
            dropped.append(hit)
    return kept, dropped


def _same(a: Chunk, b: Chunk, similarity: float) -> bool:
    """Nearly the same words, and no difference that could change the meaning.

    "Food for ten days" and "food for fourteen days" differ in one word, but that is a
    contradiction and not a copy. Both must reach the model. So a difference in a number, a name or
    a word like "not" always keeps both.
    """
    left, right = (set(re.findall(r"\w+", chunk.text)) for chunk in (a, b))
    if len(left & right) < similarity * len(left | right):
        return False
    return not any(
        word.lower() in _DECISIVE or word[0].isupper() or any(map(str.isdigit, word))
        for word in left ^ right
    )


def _age(chunk: Chunk) -> date:
    return chunk.valid_from or date.min
