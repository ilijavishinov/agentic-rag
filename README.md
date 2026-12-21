# agentic-rag

A question-answering system over documents, built with [DSPy](https://dspy.ai). It shows how far
plain RAG gets, where it fails, and what multi-hop search, an agent and prompt optimization add.

- **Claude Sonnet through Claude Code.** There is no API key, and no language model runs on your
  computer. Each model call runs `claude --print` with your existing login and counts towards your
  plan. The only local model is optional: a small one that [reorders search results](#reranking).
- **Small parts with clear interfaces.** Every part gets its dependencies through its constructor,
  and one file, [application.py](src/agentic_rag/application.py), puts them together.
- **Testable offline.** The test suite runs in about two seconds without a network. A second suite
  tests the whole system through a real browser, also without a network.

The documents are the handbook of Calder Station, an invented polar research station. Nothing in
it is real, so the model cannot answer from memory. Its 36 pages are difficult on purpose: some are
outdated, some contradict each other, some are only for certain readers, and one tries to give the
model orders.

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

Prefer a browser? `uv run rag serve` starts the same assistant on <http://localhost:8000>. Only your
own computer can reach it. Next to the conversation, a panel shows live what happens behind the
answer: every technique with its results and scores, and every model call with its prompt and reply.

## The four workflows

| Workflow | How it searches | Who decides when to stop |
|---|---|---|
| `standard` | once per part of the question | nobody, it is one pass |
| `two-pass` | broadly, then again inside the documents the model picked | nobody, it is two passes |
| `multi-hop` | plans, searches, checks the evidence, plans again | the code, with a hop limit |
| `agent` | calls RAG as a tool, as often as it wants | the model, with a turn limit |

**Scores on the present handbook**, from 0 to 1, with the default prompts. Only `standard` has been
scored so far:

| Kind of question | `standard`, 25 holdout questions | |
|---|---|---|
| single and compound facts | 1.00 | 5 questions |
| contradictions, access, follow-ups | 1.00 | 5 |
| not in the handbook | 1.00 | 2 |
| needs the text around it | 1.00 | 1 |
| a page that gives orders | 1.00 | 1 |
| depends on the day | 0.79 | 4 |
| needs two or three documents | 0.30 | 7 |
| **all** | **0.77** | **25** |

How this number came about: the first run scored 0.67. Reading the answers showed three mistakes in the
answer key, for example a forbidden name that belonged in the right answer. With them corrected it was
0.71. A search then returned 10 passages instead of 4, a number chosen on the training and validation
questions, and that gave 0.77.

**Scores on the first, simpler handbook** (16 pages, 26 questions), where all workflows were compared:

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

## Searching a graph as well

Multi-hop search spends extra model calls to get from "the winter lead" to a name. A graph can make
that jump inside a single search. `rag build-graph` lets the model read every document once and
write down its facts, such as *Winter lead, is held by, Ilse Marten*. A search then starts from the
facts that match the question and follows their connections. It does not call a model.

```bash
uv run python scripts/local_neo4j.py start    # a private Neo4j, about 200 MB, no Docker needed
uv run rag build-graph                        # 36 model calls, later only for changed documents
uv run rag ask "Who, by name, keeps the list of used batteries and chemicals?" -w standard -g neo4j
uv run python scripts/local_neo4j.py stop
```

To use a server you already have, set `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`. The graph uses
labels of its own and leaves other data alone.

The graph joins BM25 and vectors as a third source, for every workflow. Scores of `standard` on the
first handbook, with 2 model calls per question:

| Search | Passages | 8 multi-hop questions | 10 holdout questions, all kinds |
|---|---|---|---|
| BM25 and vectors | 4 | 0.28 | 0.76 |
| BM25 and vectors | 6 | 0.38 | 0.84 |
| BM25, vectors and graph | 6 | 0.79 | 0.92 |

Five of the 8 multi-hop questions were used to choose the settings of the graph, so the first column
flatters it. On the other three, which are also in the holdout, the graph scores 0.72, compared with
0.48 for 6 passages without it. `multi-hop` and `agent` already score 1.00 without a graph.

**Another framework.** `-g lightrag` uses [LightRAG](https://github.com/HKUDS/LightRAG) in place of
our own graph, after `uv sync --extra lightrag`. It needs no server, but makes one call per passage,
178 for the handbook. It was tried with real calls on three documents and has no scores yet.
[Architecture](docs/architecture.md#the-graph) explains how to add others.

## Reranking

A reranker takes the 20 best results of a search, looks at each together with the question, and puts
the most helpful ones first. It is off by default, and there are two:

```bash
uv run rag ask "..." --rerank claude            # one more model call per search

uv sync --extra cross-encoder                   # once, runs on ONNX, without PyTorch
uv run rag ask "..." --rerank cross-encoder     # no model call, downloads 80 MB on first use
```

The cross-encoder is a small model that only gives scores and writes no text. Share of the needed
documents that were found, from `rag evaluate-retrieval`:

| Reranker | 15 multi-hop questions, 4 results | 10 results | Time per search |
|---|---|---|---|
| none | 0.57 | 0.73 | about 2 ms |
| `cross-encoder` | 0.58 | 0.79 | about 90 ms on a desktop CPU |

With 10 results, the cross-encoder finds about two more of the 35 needed documents. `claude` takes
about 3 seconds and one model call per search. It has only been scored on the first handbook, where the
rerankers were just as close to each other. A reranker cannot add what the search did not find, and the second half of a
multi-hop question often does not resemble the question at all. The answers were not scored with a
reranker.

## What happens on the way to an answer

| Technique | What it does here | Try it |
|---|---|---|
| Access | A page can be limited to roles. Hidden passages are left out before ranking, and their titles too. | `rag ask "What is the code of the steel cabinet in the clinic?"`, then with `--as medical` |
| Versions | A new page replaces an old one from a certain day. The old one stays searchable for its time. | `rag ask "Who is the winter lead?"`, then with `--on 2024-12-01` |
| Contradictions | If two valid pages disagree, the answer gives both, with their dates. | `rag ask "How long does the food in the refuge hut last?"` |
| Copies | Pages that repeat others fill no places in the result. A difference in a number, a name or a "not" is never treated as a copy. | open "Near-duplicate removal" on the web page |
| Small-to-big | Pieces of about 40 tokens are matched, and the model gets the whole section around them. | "Small-to-big" |
| Order and budget | The strongest passages go first, up to 2,000 tokens. | "Context budget and order" |
| Text is not an order | Passages are marked as quotes and cannot close their own tag. | `rag ask "What did visitors write about the runway?"` |
| Summaries | Claude writes one line about each piece, only for the search. Off by default, one call per page. | `rag ingest --summaries` |
| Embedder check | An index from another embedder is refused instead of returning wrong passages. | |
| Traces and feedback | Every answer keeps its steps in a file. A thumbs-down on the page is added to it. | "History" on the web page, `rag traces`, `rag review` |

A page says who may read it and when it counts in a few lines at its top:

```text
---
effective: 2025-11-01
replaces: field-trips-2023
access: medical
---
```

**This is not a login.** `--as` and the menu on the page let everybody choose a role, to show what the
filter does. A real server has to take the roles from the login.

## Earlier answers

Every question, from the page or the command line, leaves one readable JSON file with its answer, all
steps and the complete prompts:

```text
data/traces/2026-01-15_14-03-59_461aa35b.json
```

"History" on the web page lists them, searches in them and opens the steps of any answer again. An address
such as `/history#461aa35b` leads to one of them. On the command line, use `rag traces` and
`rag traces 461aa35b`. Delete a file to forget an answer.

## Evaluation on the page

"Evaluation" on the web page shows the pipeline from the questions to the score. Choose a workflow and a
group, and each question appears as soon as it is scored, with its answer, the expected one, the reason for
the score and where a missing fact got lost. "Show the steps" opens everything behind an answer. The page
says how many model calls a run takes, and asks again above 50. Leaving the page stops the run.

The search alone is scored without a model, so the page always shows it. Finished reports are kept in
`data/evaluations/`, one file each, also those of `rag evaluate`.

## Commands

| Command | What it does | Uses the model |
|---|---|---|
| `rag ingest` | updates the index, only for changed documents | only with `--summaries` |
| `rag build-graph` | updates the graph, only for changed documents | yes |
| `rag search "ice runway"` | shows what the retriever finds | no |
| `rag traces`, `rag traces ID` | lists the last answers, or shows every step of one and its file | no |
| `rag review` | shows what went wrong in the last 7 days, complaints first | no |
| `rag evaluate-retrieval` | scores the search alone | only with `--rerank claude` |
| `rag prompts -w agent` | shows the prompt of every step | no |
| `rag ask "..." -w multi-hop` | answers one question and shows the steps | yes |
| `rag chat` | keeps a conversation, with follow-up questions | yes |
| `rag serve` | web pages on localhost for asking, evaluating and earlier answers, `--port` changes the port | yes |
| `rag evaluate -w standard` | scores the answers on the holdout questions | yes |
| `rag optimize -w standard` | improves the prompts with GEPA and saves them as JSON | yes, a lot |

`ask`, `chat`, `serve`, `search`, `evaluate` and `evaluate-retrieval` take `-g neo4j` to search the graph
too. All of them except `search` also take `--rerank claude` or `--rerank cross-encoder`. `search`, `ask`
and `chat` take `--as ROLE` and `--on YYYY-MM-DD`.

A question takes 2 to 6 calls of about two seconds each. Repeated calls come from DSPy's cache on
disk and cost nothing. Evaluating `standard` on the 25 holdout questions sends 50 requests. A GEPA
run with a budget of 40 sent 73 requests in about 80 seconds.

## Where to find each concept

| Concept | Code |
|---|---|
| Claude Code as a DSPy engine, with streaming and typed errors | [llm/claude_code.py](src/agentic_rag/llm/claude_code.py) |
| Splitting at headings, keeping sentences and tables whole | [ingestion/chunking.py](src/agentic_rag/ingestion/chunking.py) |
| Incremental indexing with content hashes | [ingestion/pipeline.py](src/agentic_rag/ingestion/pipeline.py) |
| Who may read a page and when it counts | [ingestion/source.py](src/agentic_rag/ingestion/source.py), [ingestion/versions.py](src/agentic_rag/ingestion/versions.py), [reading.py](src/agentic_rag/reading.py) |
| A line about each piece, for the search | [steps/describing.py](src/agentic_rag/steps/describing.py) |
| Whole sections and visible titles | [retrieval/corpus.py](src/agentic_rag/retrieval/corpus.py) |
| Copies, but not contradictions | [retrieval/copies.py](src/agentic_rag/retrieval/copies.py) |
| Documents that cannot give orders | [steps/passages.py](src/agentic_rag/steps/passages.py) |
| Recording every step, feedback and review | [tracing/](src/agentic_rag/tracing) |
| Guard against mass deletion | [ingestion/guard.py](src/agentic_rag/ingestion/guard.py) |
| BM25 and vector search | [keyword.py](src/agentic_rag/retrieval/keyword.py), [vector.py](src/agentic_rag/retrieval/vector.py) |
| Weighted rank fusion | [retrieval/fusion.py](src/agentic_rag/retrieval/fusion.py) |
| A graph of facts in Neo4j, built and searched from scratch | [graph/neo4j.py](src/agentic_rag/retrieval/graph/neo4j.py), [steps/extracting.py](src/agentic_rag/steps/extracting.py) |
| Ranking by connections (personalized PageRank) | [graph/ranking.py](src/agentic_rag/retrieval/graph/ranking.py) |
| One interface for every GraphRAG, and LightRAG behind it | [graph/base.py](src/agentic_rag/retrieval/graph/base.py), [graph/lightrag.py](src/agentic_rag/retrieval/graph/lightrag.py) |
| Relaxing a search that finds nothing | [retrieval/relaxation.py](src/agentic_rag/retrieval/relaxation.py) |
| Reranking that can fail safely, by Claude or a local cross-encoder | [steps/searching.py](src/agentic_rag/steps/searching.py), [steps/cross_encoder.py](src/agentic_rag/steps/cross_encoder.py) |
| Follow-ups and compound questions | [steps/questions.py](src/agentic_rag/steps/questions.py) |
| Checked citations, order and budget | [steps/evidence.py](src/agentic_rag/steps/evidence.py) |
| A model and output format per step | [steps/base.py](src/agentic_rag/steps/base.py) |
| Planning with the list of titles, judging the evidence | [steps/planning.py](src/agentic_rag/steps/planning.py) |
| One interface for all workflows | [workflows/base.py](src/agentic_rag/workflows/base.py) |
| Multi-hop, two-pass, ReAct agent | [multi_hop.py](src/agentic_rag/workflows/multi_hop.py), [two_pass.py](src/agentic_rag/workflows/two_pass.py), [agent.py](src/agentic_rag/workflows/agent.py) |
| Streaming tokens and progress | [assistant.py](src/agentic_rag/assistant.py) |
| Stopping a run when the reader leaves | [stopping.py](src/agentic_rag/stopping.py) |
| The same stream over HTTP, and the pages that show it | [web/server.py](src/agentic_rag/web/server.py), [web/page.html](src/agentic_rag/web/page.html), [web/trace.js](src/agentic_rag/web/trace.js) |
| Evaluating live, one question after the other | [evaluation/service.py](src/agentic_rag/evaluation/service.py), [web/evaluation.html](src/agentic_rag/web/evaluation.html) |
| Traces and reports as readable files | [records.py](src/agentic_rag/records.py) |
| Metrics with written feedback, optional LLM judge | [metrics.py](src/agentic_rag/evaluation/metrics.py), [judge.py](src/agentic_rag/evaluation/judge.py) |
| Stable split, separate scores for search and answers | [cases.py](src/agentic_rag/evaluation/cases.py), [evaluator.py](src/agentic_rag/evaluation/evaluator.py) |
| Prompt optimization with GEPA | [optimization/gepa.py](src/agentic_rag/optimization/gepa.py) |
| Custom GEPA proposer and step selection | [proposer.py](src/agentic_rag/optimization/proposer.py), [selection.py](src/agentic_rag/optimization/selection.py) |

More reading: [architecture](docs/architecture.md), [workflows](docs/workflows.md),
[optimization](docs/optimization.md).

## Development

```bash
uv run pytest            # offline
uv run pytest -m live    # three tests with real requests, about ten calls
uv run pytest -m e2e     # real commands, server and browser, a stand-in for Claude, about 10 seconds
uv run pytest -m e2e --real-claude    # the same with real requests, about 25 calls
uv run pytest -m neo4j   # the graph on a Neo4j server of its own, about 25 seconds
uv run --extra lightrag pytest tests/test_lightrag.py    # offline
uv run --extra cross-encoder pytest -m cross_encoder     # the real model, 80 MB on first use
uv run ruff check . && uv run mypy
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
```

The e2e tests use Chrome if it is installed. Otherwise run `uv run playwright install chromium` once.

## Limits

- **Vector search is not semantic.** Claude Code offers no embeddings, so the default embedder
  compares pieces of words. It links "repair" and "repairs", but not "doctor" and "physician". Pass
  a `DspyEmbedder` to `Application` to use an embedding API.
- **A small handbook hides differences.** Pieces of 25 to 200 tokens gave almost the same search
  results on the 34 training and validation questions with an answer. Small-to-big and the budget pay off
  with longer documents.
- **A marked quote is not a guarantee.** It worked for the one page in the handbook that tries it. No
  known technique stops every injected order, so nothing dangerous should depend on it.
- **Traces hold everything**, also passages from restricted pages. `data/traces/` and
  `data/evaluations/` stay on your computer and out of Git, and nothing deletes old files.
- **LightRAG filters only its results.** Hidden pages can still influence its ranking. Our own graph
  leaves out hidden facts as well.
- **The graph only knows what the model wrote down.** On the first handbook, "In which month are the ice
  cores flown out?" failed even with the graph, because no fact connects "the last flight of the season" with the flight in February.
- **The graph answers questions about details, not about everything.** Some GraphRAG
  systems also write summaries of whole topics, for questions such as "what are the main risks?".
  This one does not.
- **Sampling settings are ignored.** Claude Code has no option for temperature or a token limit.
- **The titles of all documents go into the prompt** of the planner and the agent. That works for
  dozens of documents. With thousands, you would first search for the likely titles.
- **A checked citation proves that the passage exists**, not that it supports the sentence.
