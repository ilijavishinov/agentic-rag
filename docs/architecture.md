# Architecture

```text
            cli.py ─────────── web/      the page and its server, on top of assistant.py
              │
        application.py        builds everything (composition root)
              │
        assistant.py          ask() and stream(), no DSPy types outside
              │
         workflows/           the order of the steps
              │
           steps/             one model call each, plus Search
          ╱       ╲
   retrieval/     DSPy        finding passages, also in a graph │ calling the model through llm/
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

**A reranker belongs to the search step, not to a retriever.** `Reranker` is a small interface:
question and passages in, positions out. `RerankPassages` asks Claude and has a prompt.
`CrossEncoderReranker` runs a small local model and has none. Optimizers find prompts by looking
through the attributes of modules, and a prompt hidden in a retriever would be invisible to them.

**A failed rerank does not cost an answer.** `Search` then keeps the original order and logs a warning.
That has two consequences. A missing package must be reported before the first search, or nobody would
notice it, so `CrossEncoderReranker.from_fastembed` checks for it at once. And `rag evaluate-retrieval`
uses `Search(strict=True)`, which raises the error, because the score of the original order would look
like a score of the reranker.

**The cross-encoder is loaded late and only once.** The first search that needs it loads it. A copy of
the reranker is the same object, so the copies an optimizer makes and all workflows of `rag serve` share
one model. A failed download is not tried again in the same run, because every search would wait for it.

**A step hides its prompt.** `PlanSearches` takes plain values and returns a list of
`PlannedSearch`. The workflow around it reads like ordinary Python. Each step may have its own
model and output format through `StepSettings`: planning and checking run at medium effort, and the
planner replies in JSON because its output is nested.

**The workflow base class fixes the frame.** `Workflow.forward` always parses the question first
and checks the citations last. Subclasses fill in the middle. Because every workflow returns the
same fields, one evaluator and one optimizer work for all of them.

**Passages are numbered once.** `Evidence` gives a chunk a number the first time it is found and
keeps it. The agent may cite `[7]` from its second lookup, and it still means the same passage at
the end.

## The graph

`GraphIndex` is the interface of a complete GraphRAG. It is a `Retriever` that can also replace and
delete documents. It does not mention entities, prompts or databases, because every framework has
its own. It fixes one thing: a search returns the chunks that were put in, because citations, the
evaluation and the fusion with BM25 and vectors need exactly those.

```text
   rag ingest                 rag build-graph                         a question
       │                            │                                     │
  KnowledgeStore ── chunks ──► GraphBuilder ── changed ──► GraphIndex ──► Retriever
                                                           ├ Neo4jGraph
                                                           └ LightRagGraph
```

**How `Neo4jGraph` searches.**

1. Find the five facts that match the words of the question best, with Neo4j's full-text index.
2. Follow the connections of the things in them, two steps far. Names that are almost the same count
   as connected, because one document writes "Amber" and another "the Amber procedure".
3. Give the things from step 1 some importance and let it flow along the connections (personalized
   PageRank). Passages that mention important things win. A thing that is mentioned everywhere passes
   on little to each, so "Station" does not connect everything with everything.

**Why the graph is merged separately.** BM25 and vectors both look for similar words and mostly agree.
With three equal votes they would outvote the graph on exactly the passages that only the graph finds.
So they are merged first and count as one vote, and the graph counts double. The graph also brings two
extra places in the result, so it adds passages without pushing out the direct matches. These numbers
were chosen on the 15 answerable training and validation questions, for `Neo4jGraph`. Another graph
may need others.

**Adding another framework.**

1. Write a subclass of `GraphIndex`. `graph/lightrag.py` is an example with a framework that has its
   own prompts and storage.
2. Write a test class that inherits from `GraphIndexContract` in
   [`graph_contract.py`](../tests/graph_contract.py) and provides a `graph` fixture. The contract
   checks, for example, that a replaced document leaves nothing behind and that a search finds a
   passage through its connections.
3. Pass it to `Application(graph=...)`, or give it a name in `GraphName` and a case in `Application`.

The same contract runs against Neo4j, LightRAG and a 40-line graph in memory, which the offline tests
use.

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

## The web page

`web/server.py` turns the events of `Assistant.stream` into one JSON object per line, and
`web/page.html` draws them. There is no build step and no JavaScript library. The server keeps no
conversation: the page sends the earlier turns with each question, as `rag chat` does in memory.

Every question uses the owner's Claude plan, so other websites must not be able to ask. The server
listens on 127.0.0.1 only, refuses other host names, and accepts only JSON, which a browser does not
send to another site without permission.

When the browser leaves, the remaining model calls would still cost something. Python cannot stop the
thread of a workflow from the outside, so `stopping.py` gives the run a signal, and the engine checks
it before and during each call. `Assistant` reads DSPy's stream to the end in a task of its own,
because a stream that is closed halfway leaves its thread waiting forever.

## How the whole system is tested

The e2e tests start `rag ingest` and `rag serve` as a user would and click through the page. Only the
`claude` program is replaced, by [`fake_claude.py`](../tests/fake_claude.py). It takes its facts from
the passages in the prompt, so it can only answer when everything before it worked. The commands get
their own DSPy cache. Otherwise the invented replies would later be served as real ones.

## How a request reaches Claude

DSPy turns a signature into a `Request` and gives it to an engine. `ClaudeCodeEngine` starts
`claude --print`, sends the prompt to its input and reads the JSON it prints. Claude Code normally
acts as a coding agent. The engine replaces its system prompt and switches off tools, settings
files, MCP servers and saved sessions, so it answers like a plain model.

The command takes one prompt, not a list of messages. A single message is sent as it is. Several
messages, which happen after the first lookup of an agent, are written out as a transcript.

Errors are translated into DSPy's error types. DSPy retries rate limits, timeouts and server
errors, and stops at once for a wrong model name or a missing login.
