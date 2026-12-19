# How the prompts are optimized

DSPy separates *what* a step does (its signature) from *how* it is asked (its instruction and its
examples). An optimizer changes only the second part. The result is a JSON file that you can read,
compare and put under version control.

```bash
uv run rag optimize -w standard -o gepa --budget 40
uv run rag prompts  -w standard prompts/standard-gepa.json   # what changed
uv run rag evaluate -w standard -p prompts/standard-gepa.json
```

## What every optimizer needs

**Questions in three groups.** Optimizers learn from *train*, choose between candidates with
*validation*, and never see *holdout*. Only the holdout score is honest. The group depends on a hash
of the question's id, so new questions never move old ones.

**A metric.** 70% of the score is for the expected facts, 30% for citing the needed documents. A
refusal is right when the documents have no answer, and wrong otherwise. The metric also explains
itself:

```text
0.15  Gave up, but the documents do answer this. Expected: February, with flight S4.
      Not cited: ['supply-flights']. The searches [...] never found ['supply-flights'].
```

The part about the searches does not change the score. It is there because it tells the reader
which step to blame.

## Three optimizers

| | Changes | Learns from | Cost |
|---|---|---|---|
| Bootstrap | examples | its own good runs | at most one run per training question |
| MIPROv2 | instructions and examples | scores | one validation round per trial, plus the setup |
| GEPA | instructions | scores and written feedback | set by the budget |

Only GEPA has been run with Claude for this project so far. Bootstrap and MIPROv2 are tested with
the fake model, which shows that they work but not how much they help.

**Bootstrap** runs the training questions. When a run scores at least 0.9, the inputs and outputs
of its steps become few-shot examples.

**MIPROv2** collects examples in the same way and writes several new instructions per step. Then it
tries combinations, and prefers ones that resemble those that worked.

**GEPA** works like a careful colleague:

1. Run three training questions and collect score and feedback.
2. Choose one step and show its instruction, inputs, outputs and feedback to the reflection model.
   This is also Sonnet, but at high effort.
3. The reflection model writes a new instruction.
4. Run the same three questions again. If the score did not improve, drop the idea.
5. Otherwise score it on the validation questions. Keep every version that is best on at least one.

Two parts of GEPA are our own:

- [`StepRotation`](../src/agentic_rag/optimization/selection.py) decides which step is next. With
  `--step write_answer`, only that step changes. Use it when you know where the problem is.
- [`GeneralRuleProposer`](../src/agentic_rag/optimization/proposer.py) writes the new instruction. It
  asks for rules without names or numbers from the failed runs, and rejects long texts. Without such
  a limit, a prompt can end up containing the answers to the training questions.

## A real run

`rag optimize -w standard -o gepa --budget 40` sent 73 requests and took about 80 seconds. Of six
rounds, one was skipped because all three runs were already perfect, four ideas brought no
improvement, and the last one was kept. It tells the parser to add words that a document might use:

> Where the user describes a role, object, or rule in loose everyday wording, you may add one or
> two alternative words that a document would likely use for the same thing

| `standard` workflow | Before | After |
|---|---|---|
| Validation, 7 questions | 0.88 | 1.00 |
| Holdout, 10 questions | 0.76 | 0.83 |

How to read this:

- **The validation score is too good.** GEPA selected for it. The holdout gain is smaller, as usual.
- **The holdout gain is one question.** With ten questions, that can be luck. A serious comparison
  needs many more questions, or at least several runs.
- **The limit is the workflow, not the prompt.** The optimized version still fails most questions
  that need a name from a second document. `multi-hop` solves them with its default prompts. Check
  the source recall before you optimize: if the passages were never found, change the search.

The file from this run is [prompts/standard-gepa.json](../prompts/standard-gepa.json).
