# agentic-rag

A learning project: RAG in DSPy 3.5 from a single search to multi-hop and an agent, with evaluation
and prompt optimization. Read `README.md` for the overview, `docs/architecture.md` for the design,
`docs/workflows.md` for the four workflows and `docs/optimization.md` for GEPA.

## Commands

```bash
uv sync
uv run pytest                        # offline, about two seconds
uv run pytest -m live                # real Claude calls, about ten
uv run pytest -m e2e                 # commands, server and browser with a stand-in for Claude
uv run pytest -m e2e --real-claude   # the same with real calls, about 25
uv run pytest -m neo4j               # the graph on a throwaway Neo4j, about 25 seconds
uv run --extra lightrag pytest tests/test_lightrag.py   # skipped when LightRAG is not installed
uv run --extra cross-encoder pytest -m cross_encoder     # the real model, 80 MB on first use
uv run ruff check . && uv run ruff format . && uv run mypy
uv run rag ingest                    # needed once, and after changes in data/handbook
uv run python scripts/local_neo4j.py start   # also stop and status, all in .neo4j/
uv run rag build-graph               # real calls: 16 for Neo4j, about 60 with -g lightrag
uv run rag ask "..." -g neo4j        # searches the graph too
uv run rag ask "..." -w multi-hop    # standard | two-pass | multi-hop | agent
uv run rag serve                     # web page on http://localhost:8000
uv run rag evaluate -w standard      # holdout questions by default
uv run rag evaluate-retrieval --rerank cross-encoder     # free; `--rerank claude` makes 24 real calls
```

## Rules

- All LLM calls go to Claude Sonnet through Claude Code. Do not add API keys or local LLMs. A small
  local cross-encoder for reranking is allowed as an optional extra. Embeddings stay without local
  models.
- Real calls use the owner's Claude plan. Test with the fake model first, and ask before an
  optimizer run or an evaluation of more than about 50 calls.
- The repository is public. Everything in it must stand on its own: only the invented handbook as
  data, no names of real companies or other projects, no local paths, no private information.
- Report scores with the number of questions. Never quote a score from the training or validation
  group as the result of an optimizer.
- When behaviour changes, update the tests and the docs in the same commit.

## Code conventions

- Dependencies come in through the constructor. Only `application.py` decides which parts are used.
- Imports point down: cli, application, assistant, workflows, steps, retrieval, domain. `web` sits on
  `assistant` and knows nothing about `application`.
- A model call is a `Step`: a signature, a `forward` with plain Python types, and a `describe` for the
  progress display. Put new prompts there and nowhere else.
- A new workflow subclasses `EvidenceWorkflow` (implement `gather`) or `Workflow` (implement `run`),
  and gets a name and a builder in `application.py`.
- A new GraphRAG subclasses `GraphIndex`, passes `tests/graph_contract.py` and gets a `GraphName` and a
  case in `application.py`. Only `graph/lightrag.py` may import `lightrag`, and only when it is chosen.
- A new reranker implements `Reranker`, gets a `RerankerName` and a case in `application.py`, and runs
  through the shared tests in `tests/test_reranking.py`. Only `steps/cross_encoder.py` may import
  `fastembed`, and only when it is chosen.
- GEPA is the only optimizer. A new metric subclasses `Metric`.
- Docstrings say why, in plain words. Type hints everywhere, mypy must pass.

## Things that already went wrong once

- A ReAct tool must not hold a reference to its workflow. Optimizers deep-copy programs, and the tool
  of the copy would still use the prompts of the original. See `workflows/agent.py`.
- `dspy.Module` has its own metaclass and cannot be combined with `ABC`.
- DSPy's cache key does not contain the settings of a custom engine, so the effort level is part of
  the model name in `llm/models.py`.
- An empty reasoning field (`plan` or `next_thought`) makes DSPy retry in JSON format, which costs a
  second call. Other text fields may be empty. The fake model in `tests/conftest.py` therefore fills
  unused fields with "...".
- `PlanSearches` and `CheckEvidence` carry their own model in `multi-hop`, so `dspy.context(lm=fake)`
  does not stop them from calling Claude. Pass a fake `models` to `Application`, as `test_cli.py` does.
- A test that puts a fake `claude` on the PATH must set `DSPY_CACHEDIR`. See `tests/test_e2e.py`.
- A DSPy stream must be read to its end. Closing it halfway leaves its thread waiting forever and Python
  cannot exit. See `Assistant.stream`.
- DSPy 3.5 removed `lm(messages=...)`. Outside of a `Step`, build a `dspy.lm15.Request`. A scripted
  function in place of the model does not notice this, so test through `Application`.
- Never run tests against the graph on port 7687. It cost real calls. `test_neo4j.py` starts its own.
- Do not turn every Neo4j error into `GraphUnavailableError`. It once hid a mistake in a query.
- `Search` hides errors of a reranker on purpose. Check what a reranker needs when it is built, and use
  `strict=True` to score one. Otherwise the original order gets the score.
- Expected facts in `data/questions.json` match whole words. End one with `*` to accept other endings.
- Source recall counts documents, not passages. It can be 1.0 while the needed passage is missing.

## Where things stand

Default prompts: `standard` 0.28, `two-pass` 0.57, `multi-hop` 1.00 and `agent` 1.00 on the 8 multi-hop
questions. One small GEPA run on `standard` moved the holdout (10 questions) from 0.76 to 0.83.

With `-g neo4j`, `standard` scores 0.79 on the 8 multi-hop questions (0.38 with as many passages and no
graph) and 0.92 on the holdout (10 questions, 0.84 without). The settings of the graph were chosen on
train and validation questions, which include 5 of those 8. LightRAG has no scores yet.

Rerankers, document recall on the 8 multi-hop questions with 4 and 6 results: none 0.69 and 0.69,
`claude` 0.75 and 0.75, `cross-encoder` 0.69 and 0.75. One document is 0.06, so this decides little.

Open ends, most useful first:

1. The question set is too small and too easy for `multi-hop` and `agent`. Add questions that need
   three hops, questions with conflicting or outdated passages, and more unanswerable ones.
2. Passage-level recall, so that search problems inside the right document become visible.
3. Semantic embeddings through an API (`DspyEmbedder` is ready), compared with the default.
4. Answers with a reranker (`rag evaluate --rerank ...`). Only the search has been scored with one.
