# agentic-rag

A question-answering system over documents, built with [DSPy](https://dspy.ai). It shows how far
plain RAG gets, where it fails, and what multi-hop search, an agent and prompt optimization add.

- **Claude Sonnet through Claude Code.** There is no API key and no local model. Each model call
  runs `claude --print` with your existing login and counts towards your plan.
- **Small parts with clear interfaces.** Every part gets its dependencies through its constructor,
  and one file, [application.py](src/agentic_rag/application.py), puts them together.
- **Testable offline.** The test suite runs in about two seconds without a network.

The documents are the handbook of Calder Station, an invented polar research station. Nothing in
it is real, so the model cannot answer from memory.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and [Claude Code](https://code.claude.com), logged in.

```bash
git clone git@github.com:ilijavishinov/agentic-rag.git && cd agentic-rag
uv sync
uv run rag ingest
uv run rag ask "What is the name of the person who must allow someone to open a generator's engine block?"
```

```text
  Reading the question
  Searching: permission required to open generator engine block
  Searching: station roles who authorizes generator maintenance
  Checking whether the passages are enough
  Writing the answer

Ilse Marten. Opening the engine block needs written permission from the winter lead [1], and the
winter lead is Ilse Marten [7].

  [1] Backup Generators > Repairs
  [7] Station Roles > Who holds which role
```

No document contains the whole answer. One says "the winter lead", another says who that is. Try
the same question with `-w standard` to see one search fail.

## The four workflows

| Workflow | How it searches | Who decides when to stop |
|---|---|---|
| `standard` | once per part of the question | nobody, it is one pass |
| `two-pass` | broadly, then again inside the documents the model picked | nobody, it is two passes |
| `multi-hop` | plans, searches, checks the evidence, plans again | the code, with a hop limit |
| `agent` | calls RAG as a tool, as often as it wants | the model, with a turn limit |

Scores with the default prompts, from 0 to 1:

| Workflow | 8 multi-hop questions | 10 holdout questions, all kinds | Model calls per question |
|---|---|---|---|
| `standard` | 0.28 | 0.76 | 2.0 |
| `two-pass` | 0.57 | 1.00 | 3.2 |
| `multi-hop` | 1.00 | 1.00 | 4.5 |
| `agent` | 1.00 | 1.00 | 6.0 |

Three of the holdout questions are multi-hop and also count in the first column. The calls are
from the holdout run. On the holdout set, the only questions that any workflow got wrong were
multi-hop ones, so the extra calls pay off when one fact leads to the next. The set is small and was
written for this project: it shows the pattern, not how the workflows compare in general.

[How the workflows work](docs/workflows.md) walks through each one.

## Commands

| Command | What it does | Uses the model |
|---|---|---|
| `rag ingest` | updates the index, only for changed documents | no |
| `rag search "ice runway"` | shows what the retriever finds | no |
| `rag evaluate-retrieval` | scores the search alone | no |
| `rag prompts -w agent` | shows the prompt of every step | no |
| `rag ask "..." -w multi-hop` | answers one question and shows the steps | yes |
| `rag chat` | keeps a conversation, with follow-up questions | yes |
| `rag evaluate -w standard` | scores the answers on the holdout questions | yes |
| `rag optimize -w standard -o gepa` | improves the prompts and saves them as JSON | yes, a lot |

A question takes 2 to 6 calls of about two seconds each. Repeated calls come from DSPy's cache on
disk and cost nothing. Evaluating `standard` on the holdout took 15 seconds and `multi-hop` 40. A GEPA
run with a budget of 40 sent 73 requests in about 80 seconds.

## Where to find each concept

| Concept | Code |
|---|---|
| Claude Code as a DSPy engine, with streaming and typed errors | [llm/claude_code.py](src/agentic_rag/llm/claude_code.py) |
| Splitting at headings, keeping sentences and tables whole | [ingestion/chunking.py](src/agentic_rag/ingestion/chunking.py) |
| Incremental indexing with content hashes | [ingestion/pipeline.py](src/agentic_rag/ingestion/pipeline.py) |
| Guard against mass deletion | [ingestion/guard.py](src/agentic_rag/ingestion/guard.py) |
| BM25 and vector search | [keyword.py](src/agentic_rag/retrieval/keyword.py), [vector.py](src/agentic_rag/retrieval/vector.py) |
| Weighted rank fusion | [retrieval/fusion.py](src/agentic_rag/retrieval/fusion.py) |
| Relaxing a search that finds nothing | [retrieval/relaxation.py](src/agentic_rag/retrieval/relaxation.py) |
| Reranking that can fail safely | [steps/searching.py](src/agentic_rag/steps/searching.py) |
| Follow-ups and compound questions | [steps/questions.py](src/agentic_rag/steps/questions.py) |
| Checked citations | [steps/evidence.py](src/agentic_rag/steps/evidence.py) |
| A model and output format per step | [steps/base.py](src/agentic_rag/steps/base.py) |
| Planning with the list of titles, judging the evidence | [steps/planning.py](src/agentic_rag/steps/planning.py) |
| One interface for all workflows | [workflows/base.py](src/agentic_rag/workflows/base.py) |
| Multi-hop, two-pass, ReAct agent | [multi_hop.py](src/agentic_rag/workflows/multi_hop.py), [two_pass.py](src/agentic_rag/workflows/two_pass.py), [agent.py](src/agentic_rag/workflows/agent.py) |
| Streaming tokens and progress | [assistant.py](src/agentic_rag/assistant.py) |
| Metrics with written feedback, optional LLM judge | [metrics.py](src/agentic_rag/evaluation/metrics.py), [judge.py](src/agentic_rag/evaluation/judge.py) |
| Stable split, separate scores for search and answers | [cases.py](src/agentic_rag/evaluation/cases.py), [evaluator.py](src/agentic_rag/evaluation/evaluator.py) |
| Bootstrap, MIPROv2 and GEPA behind one interface | [optimization/](src/agentic_rag/optimization) |
| Custom GEPA proposer and step selection | [proposer.py](src/agentic_rag/optimization/proposer.py), [selection.py](src/agentic_rag/optimization/selection.py) |

More reading: [architecture](docs/architecture.md), [workflows](docs/workflows.md),
[optimization](docs/optimization.md).

## Development

```bash
uv run pytest            # offline
uv run pytest -m live    # three tests with real requests, about ten calls
uv run ruff check . && uv run mypy
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
```

## Limits

- **Vector search is not semantic.** Claude Code offers no embeddings, so the default embedder
  compares pieces of words. It links "repair" and "repairs", but not "doctor" and "physician". Pass
  a `DspyEmbedder` to `Application` to use an embedding API.
- **Sampling settings are ignored.** Claude Code has no option for temperature or a token limit.
- **The titles of all documents go into the prompt** of the planner and the agent. That works for
  dozens of documents. With thousands, you would first search for the likely titles.
- **A checked citation proves that the passage exists**, not that it supports the sentence.
