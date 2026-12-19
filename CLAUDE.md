# agentic-rag

A learning project: RAG in DSPy 3.5 from a single search to multi-hop and an agent, with evaluation
and prompt optimization. Read `README.md` for the overview, `docs/architecture.md` for the design,
`docs/workflows.md` for the four workflows and `docs/optimization.md` for the optimizers.

## Commands

```bash
uv sync
uv run pytest                        # offline, about two seconds
uv run pytest -m live                # real Claude calls, about ten
uv run ruff check . && uv run ruff format . && uv run mypy
uv run rag ingest                    # needed once, and after changes in data/handbook
uv run rag ask "..." -w multi-hop    # standard | two-pass | multi-hop | agent
uv run rag evaluate -w standard      # holdout questions by default
```

## Rules

- All model calls go to Claude Sonnet through Claude Code (`llm/claude_code.py`). Do not add API keys
  or local models, for embeddings either.
- Real calls use the owner's Claude plan. Test with the fake model first, and ask before an
  optimizer run or an evaluation of more than about 50 calls.
- The repository is public. Everything in it must stand on its own: only the invented handbook as
  data, no names of real companies or other projects, no local paths, no private information.
- Report scores with the number of questions. Never quote a score from the training or validation
  group as the result of an optimizer.
- When behaviour changes, update the tests and the docs in the same commit.

## Code conventions

- Dependencies come in through the constructor. Only `application.py` decides which parts are used.
- Imports point down: cli, application, assistant, workflows, steps, retrieval, domain.
- A model call is a `Step`: a signature, a `forward` with plain Python types, and a `describe` for the
  progress display. Put new prompts there and nowhere else.
- A new workflow subclasses `EvidenceWorkflow` (implement `gather`) or `Workflow` (implement `run`),
  and gets a name and a builder in `application.py`.
- A new optimizer subclasses `PromptOptimizer`, a new metric subclasses `Metric`.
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
- Source recall counts documents, not passages. It can be 1.0 while the needed passage is missing.

## Where things stand

Default prompts: `standard` 0.28, `two-pass` 0.57, `multi-hop` 1.00 and `agent` 1.00 on the 8 multi-hop
questions. One small GEPA run on `standard` moved the holdout (10 questions) from 0.76 to 0.83.

Open ends, most useful first:

1. The question set is too small and too easy for `multi-hop` and `agent`. Add questions that need
   three hops, questions with conflicting or outdated passages, and more unanswerable ones.
2. Bootstrap and MIPROv2 have only run with the fake model.
3. Passage-level recall, so that search problems inside the right document become visible.
4. Semantic embeddings through an API (`DspyEmbedder` is ready), compared with the default.
5. The reranker works but has never been evaluated (`--rerank`).
