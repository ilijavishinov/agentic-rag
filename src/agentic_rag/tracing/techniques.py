"""The names of everything that can happen on the way to an answer.

The explanations are shown next to the steps on the web page, so they are written for a reader who
does not know the technique.
"""

from __future__ import annotations

from enum import Enum


class Technique(Enum):
    """Each value is (group, name, explanation)."""

    REWRITING = (
        "understand",
        "Conversational rewriting",
        "Turns a follow-up such as “And the second one?” into a question that can be searched on "
        "its own, and splits a question that asks several things.",
    )
    PLANNING = (
        "reason",
        "Query planning",
        "The model decides what to search for next, from what is known and what is missing.",
    )
    EVIDENCE_CHECK = (
        "reason",
        "Evidence check",
        "The model judges whether the passages are enough. If not, it names what is missing and "
        "the next search looks for that.",
    )
    PICKING = (
        "reason",
        "Document picking",
        "The model picks promising documents, and a second search looks only inside those.",
    )
    AGENT = (
        "reason",
        "ReAct agent",
        "The model thinks, uses a tool, reads the result and repeats until it can answer.",
    )
    LOOK_UP = (
        "reason",
        "Tool call: look_up",
        "The agent's tool. A complete small RAG run: search, then a short cited answer.",
    )
    SEARCH = ("retrieve", "Search", "Everything between one query and its final passages.")
    VISIBILITY = (
        "retrieve",
        "Access and date filter",
        "Passages this reader may not see, and rules that do not count on this day, are left out "
        "before anything is ranked. The model never sees them.",
    )
    KEYWORDS = (
        "retrieve",
        "BM25 keyword search",
        "Finds passages with the same words. Rare words count more. Strong on names and numbers.",
    )
    VECTORS = (
        "retrieve",
        "Vector search",
        "Compares the query and each passage as vectors, so similar wording is found too.",
    )
    GRAPH = (
        "retrieve",
        "Graph search",
        "Starts from matching facts and follows their connections into other documents.",
    )
    FUSION = (
        "retrieve",
        "Rank fusion",
        "Merges several result lists by position, because their scores cannot be compared.",
    )
    RELAXATION = (
        "retrieve",
        "Query relaxation",
        "The query demanded words that no passage has, so it is tried again with fewer demands.",
    )
    COPIES = (
        "retrieve",
        "Near-duplicate removal",
        "Keeps one of several passages that say the same, so copies do not fill the results.",
    )
    RERANKING = (
        "retrieve",
        "Reranking",
        "Looks at each candidate together with the question and sorts them again.",
    )
    WHOLE_SECTIONS = (
        "retrieve",
        "Small-to-big",
        "Small pieces are matched precisely. The model then gets the whole section around them.",
    )
    CONTEXT = (
        "write",
        "Context budget and order",
        "Sends the strongest passages first and stops at a limit. Models overlook things in the "
        "middle of a long text. Commands inside passages are marked as plain text.",
    )
    WRITING = (
        "write",
        "Answer generation",
        "Writes the answer from the passages only, with a source after each fact. If the sources "
        "contradict each other, it says so and shows both.",
    )
    CITATIONS = (
        "write",
        "Citation check",
        "Removes every source number that matches no passage.",
    )
    MODEL_CALL = ("model", "Model call", "One request to Claude, or its saved reply.")

    @property
    def group(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def explanation(self) -> str:
        return self.value[2]
