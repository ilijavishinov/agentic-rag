"""A stand-in for the `claude` program, used by the e2e tests.

It follows a few fixed rules and takes every fact from the passages in its prompt. An answer is
therefore only right when ingestion, search, numbering and all the steps in between worked.
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Any

from replies import wanted_fields, write_reply

# Words in the question -> sentences to look for in the passages, and what to answer then.
RULES = {
    "engine block": [
        ("written permission from the winter lead", "The winter lead must allow it"),
        ("| Winter lead | Ilse Marten |", "and that is Ilse Marten"),
    ],
    "holds the role": [("| Winter lead | Ilse Marten |", "The winter lead is Ilse Marten")],
    "deputy of the winter lead": [("| Ilse Marten | Tomas Reuben |", "It is Tomas Reuben")],
    "refuge hut last": [
        ("holds food for ten days", "Ten days"),
        ("lasts for fourteen days", "or fourteen days"),
    ],
    # [99] never exists, so it must be gone from the finished answer.
    "runway": [("1.2 metres", "At least 1.2 metres [99]")],
}


def facts(question: str, passages: str) -> tuple[str, bool]:
    """The answer that the passages support, and whether it is complete."""
    numbered = re.findall(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", passages, re.DOTALL)
    rules = next((rule for key, rule in RULES.items() if key in question.lower()), [])
    found = [
        f"{statement} [{number}]"
        for evidence, statement in rules
        for number, text in numbered
        if evidence in text
    ]
    return ", ".join(found) + "." if found else "", bool(rules) and len(found) == len(rules)


def reply(prompt: str, fields: list[str]) -> dict[str, Any]:
    def given(name: str) -> str:
        pattern = rf"(?:<{name}>|\[\[ ## {name} ## \]\])\n(.*?)\n(?:</{name}>|\n\[\[)"
        match = re.search(pattern, prompt, re.DOTALL)
        return match[1] if match else ""

    question = given("question")
    match fields[0]:
        case "standalone_question":
            if "winter lead" in given("conversation"):
                question = question.replace("the deputy", "the deputy of the winter lead")
            return {"standalone_question": question, "separate_questions": [question]}
        case "searches":
            knows_role = "permission from the winter lead" in given("passages")
            query = "Who holds the role of winter lead?" if knows_role else question
            return {"searches": [{"query": query, "required_words": []}]}
        case "document_ids":
            return {"document_ids": [given("candidates").split(" | ")[0]]}
        case "plan":  # The reasoning field of the evidence check.
            enough = facts(question, given("passages"))[1]
            return {"plan": "...", "enough": enough, "missing": "" if enough else "a name"}
        case "answer":
            answer, _ = facts(question, given("passages"))
            return {
                "answer": answer or "The handbook does not say.",
                "answered": bool(answer),
                "disagreement": "Ten or fourteen days." if " or fourteen" in answer else "none",
            }
        case "next_thought":
            results = re.findall(r"Result of look_up:\n(.*?)\n</turn>", prompt, re.DOTALL)
            if not results:
                return _call("look_up", question=question)
            if "winter lead" in results[-1] and "Ilse" not in results[-1]:
                return _call("look_up", question="Who holds the role of winter lead?")
            return _call("submit", answer=" ".join(results), answered=True)
    raise ValueError(f"No rule for a step with the outputs {fields}")


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {"next_thought": "...", "tool_calls": {"tool_calls": [{"name": name, "args": args}]}}


def show(**event: Any) -> None:
    print(json.dumps(event), flush=True)


def main() -> None:
    prompt = sys.stdin.read()
    if "take your time" in prompt:
        time.sleep(1)
    if "log me out" in prompt:
        show(type="result", is_error=True, api_error_status=401, result="Please run /login")
        sys.exit(1)
    fields, as_json = wanted_fields(prompt.rsplit('<turn role="user">', maxsplit=1)[-1])
    text = write_reply(reply(prompt, fields), as_json=as_json)
    if "stream-json" in sys.argv:
        for piece in re.findall(r".{1,12}", text, re.DOTALL):
            delta = {"type": "text_delta", "text": piece}
            show(type="stream_event", event={"type": "content_block_delta", "delta": delta})
            time.sleep(0.005)
    show(type="result", is_error=False, result=text, stop_reason="end_turn", usage={})


if __name__ == "__main__":
    main()
