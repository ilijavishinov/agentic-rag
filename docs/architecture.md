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
          ╱       ╲           (all of them report to tracing/)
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

**The reader is set once.** Several places start searches: the planner's queries, the second pass, the
agent's tool. If each had to pass on who is asking, one of them would forget it some day and leak a
restricted passage. So `Workflow.forward` sets the reader in a context variable, and `Search` adds it to
every query. Nothing else can start a search. Whoever forgets the reader entirely gets the default, which
has no roles. `test_no_prompt_of_any_workflow_holds_a_secret` reads every prompt of every workflow,
because a good answer does not prove that the model was told nothing.

**The filter runs before the ranking.** `SearchQuery.allows` is checked by every retriever. If the
results were filtered afterwards, hidden passages would take up places, and the reader would get fewer
results for a reason that nobody can see. Titles are filtered as well: "Incident Report of August 2025"
already says something.

**Old versions stay in the index.** `with_validity` gives a replaced page an end date. Deleting it would
make "what was the rule in 2024?" unanswerable, and a page announced for next year would count today.

**A contradiction is not a copy.** "Food for ten days" and "food for fourteen days" share almost all
words. `without_copies` therefore looks at what differs, and keeps both if it is a number, a name or a
word like "not". The answer step is told to show both sides, and says in a field of its own what they
disagree about.

**An order in a document is a quote.** The sentence that says so is part of the passages, not of the
instructions, because GEPA rewrites instructions. `as_quote` also makes sure that a text cannot close
the `<passages>` tag or look like the number of another passage.

**The index remembers how it was made.** It stores the version of the embedder and refuses to be searched
with another one. It also stores whether summaries were chosen. Otherwise, the next plain `rag ingest`
would see different chunks and throw the paid lines away.

## Following a question

Every part reports what it does with `stage(...)`: which technique, what went in, what came out. A stage
that starts inside another belongs to it, so the stages form a tree. Nobody has to pass a recorder around,
and without one, reporting does nothing.

```text
   stage(...) in every part ──► Recorder ──► StageChanged ──► the panel on the page, live
                                    │
                                    └──► TraceStore ◄── thumbs up or down ──► History, rag review
```

Model calls are reported by a DSPy callback, so that calls which DSPy makes on its own are included too.
A reply from DSPy's cache looks exactly like a new one there. Only the engine knows the difference, so it
marks the real requests.

`rag evaluate` uses the same stages to say where a missing fact got lost: never found, ranked too low, cut
by the budget, or ignored by the model. Each of these needs a different repair.

Traces and evaluation reports are JSON files, one each, written by `RecordFolder`. A database would be
faster, but nobody can open it in an editor or search it with `grep`. The time comes first in the name, so
sorting the names sorts the answers. A file gets its name only when it is complete, and a damaged one is
skipped.

## The graph

`GraphIndex` is the interface of a complete GraphRAG. It is a `Retriever` that can also replace and
delete documents. It does not mention entities, prompts or databases, because every framework has
its own. It fixes one thing: a search returns the chunks that were put in, because citations, the
evaluation and the fusion with BM25 and vectors need exactly those.

The graph is updated by a command of its own, so it can be older than the index. `CurrentGraph` stands
between the two and drops every result that the index does not have in the same words. The access rules
of the index apply, not the old ones in the graph.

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
   passage through its connections. It also checks that restricted and outdated passages stay hidden.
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

## The web pages

`web/server.py` turns the events of `Assistant.stream` into one JSON object per line, and
`web/page.html` draws them. `web/trace.js` draws the steps of an answer, on this page and on those for
evaluating and for earlier answers. There is no build step and no JavaScript library. The server keeps no
conversation: the page sends the earlier turns with each question, as `rag chat` does in memory. When
another role or day is chosen, the page forgets the earlier turns, or an answer for the doctor would be
part of the next prompt for everyone.

Every question uses the owner's Claude plan, so other websites must not be able to ask. The server
listens on 127.0.0.1 only, refuses other host names, and accepts only JSON, which a browser does not
send to another site without permission.

When the browser leaves, the remaining model calls would still cost something. Python cannot stop the
thread of a workflow from the outside, so `stopping.py` gives the run a signal, and the engine checks
it before and during each call. `Assistant` reads DSPy's stream to the end in a task of its own,
because a stream that is closed halfway leaves its thread waiting forever.

`EvaluationService` runs evaluations for the page. `Evaluator` tells it about each question as soon as it
is scored, from the threads of `dspy.Evaluate`, and the service passes that on in the same format. Only
one evaluation runs at a time. A run that was left keeps no report, because a score of half the questions
would look like a score of all. Its replies are in DSPy's cache, so the next run continues for free.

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
