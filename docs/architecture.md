# Architecture

```text
            cli.py
              │
        application.py        builds everything (composition root)
              │
        assistant.py          ask() and stream(), no DSPy types outside
              │
         workflows/           the order of the steps
              │
           steps/             one model call each, plus Search
          ╱       ╲
   retrieval/     DSPy        finding passages │ calling the model through llm/
       │
   ingestion/                 fills the store that retrieval reads

   evaluation/  and  optimization/  run workflows from the outside
```

Imports only point down this picture. Steps never import `llm/`: they call DSPy, and `Application`
tells DSPy to use Claude Code. `domain.py` holds the shared data types, such as `Chunk` and
`Answer`, and imports nothing from the project.

## Design decisions

**One place builds the objects.** No class creates its own dependencies. `Application` is the only
code that knows that hybrid search consists of BM25 and vectors. Tests build the same classes with
fakes.

**Retrievers wrap retrievers.** `HybridRetriever` and `RelaxingRetriever` are retrievers that hold
other retrievers. Each adds one behaviour, and you can stack them in any order:

```python
RelaxingRetriever(
    HybridRetriever([WeightedRetriever(keyword, 1.0), WeightedRetriever(vector, 1.0)])
)
```

**The reranker is a step, not a retriever.** It has a prompt. Optimizers find prompts by looking
through the attributes of modules, and a prompt hidden in a retriever would be invisible to them.

**A step hides its prompt.** `PlanSearches` takes plain values and returns a list of
`PlannedSearch`. The workflow around it reads like ordinary Python. Each step may have its own
model and output format through `StepSettings`: planning and checking run at medium effort, and the
planner replies in JSON because its output is nested.

**The workflow base class fixes the frame.** `Workflow.forward` always parses the question first
and checks the citations last. Subclasses fill in the middle. Because every workflow returns the
same fields, there is only one evaluator and one set of optimizers.

**Passages are numbered once.** `Evidence` gives a chunk a number the first time it is found and
keeps it. The agent may cite `[7]` from its second lookup, and it still means the same passage at
the end.

## Three details that are easy to get wrong

**Copied agents.** Optimizers work on deep copies of a program. If a tool is a method of the
workflow, the tool of the copy still belongs to the original. The optimizer then changes prompts
that are never used, and nothing reports an error. Here the tool is a plain function that finds
the current run in a context variable. `test_a_copied_agent_uses_its_own_prompts` guards this.

**Metaclasses.** `dspy.Module` has its own metaclass, so a class cannot inherit from both
`dspy.Module` and `ABC`. The abstract methods of workflows raise `NotImplementedError` instead.

**Cache keys.** DSPy's cache key contains the model name, but not the settings inside a custom
engine. The effort level is therefore part of the name. Otherwise a high-effort request could get
a cached low-effort reply.

## How a request reaches Claude

DSPy turns a signature into a `Request` and gives it to an engine. `ClaudeCodeEngine` starts
`claude --print`, sends the prompt to its input and reads the JSON it prints. Claude Code normally
acts as a coding agent. The engine replaces its system prompt and switches off tools, settings
files, MCP servers and saved sessions, so it answers like a plain model.

The command takes one prompt, not a list of messages. A single message is sent as it is. Several
messages, which happen with few-shot examples, are written out as a transcript.

Errors are translated into DSPy's error types. DSPy retries rate limits, timeouts and server
errors, and stops at once for a wrong model name or a missing login.
