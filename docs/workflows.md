# How the workflows work

All four start by parsing the question and end by checking the citations. They differ in how they
collect passages. The example throughout:

> What is the name of the person who must allow someone to open a generator's engine block?

`generators.md` says that the winter lead must give permission. `station-roles.md` says that the
winter lead is Ilse Marten. The question contains no word that points to the second document.

## Before and after

**Parsing** makes a follow-up question complete ("And who is the deputy?" becomes "Who is the
deputy of the winter lead?") and splits a compound question into parts. Dependent questions stay
whole, because the second half cannot be searched before the first is answered.

**Every search** then goes through the same stations, whichever workflow starts it:

```text
filter by reader and day ► BM25, vectors, graph ► merge ► drop copies ► rerank ► whole sections ► cut
```

Reranking and the graph are optional. The passages of all searches are collected, and each prompt gets
the strongest ones first, up to a limit. Being found by several searches makes a passage stronger.

**Checking citations** removes every `[n]` that matches no retrieved passage and reports it.

## Standard

Search once per part, then answer. The search finds the passage about the engine block. The
passage with the name never shows up, so a good answer is "the winter lead, no name given".

2 model calls: parse, answer.

## Two-pass

1. Search broadly, with twice as many results.
2. Show the model a short excerpt from each document and let it pick up to three.
3. Search again, only inside those.
4. Merge both result lists with rank fusion. The second list counts double.

This helps when the right *document* is found but the right *passage* ranks too low, as in "How
many people fit in the vehicle we have to use?". It cannot help in our example: the document with
the name is not among the first results, so nobody can pick it.

3 model calls: parse, pick, answer.

## Multi-hop

```text
       ┌─────────────────────────────────────────┐
       ▼                                         │ what is missing
  plan searches ──► search ──► enough evidence? ─┤
                                                 │ yes, or hop limit
                                                 ▼
                                               answer
```

The planner sees the question, the passages so far, what is missing, the earlier searches and the
titles of all documents that the reader may see. The titles matter: a planner that sees "Station Roles" in the list can
search for roles, and it does not look for documents that do not exist.

In our example the planner noticed this at once and planned both searches in the first hop. When it
does not, the check says "the name of the winter lead is missing" and the next plan uses that.

The loop ends when the evidence is enough, when the planner has no new idea, or at the hop limit.
After the last hop the check is skipped, because its result could not change anything.

If the planner demands a word that no passage contains, `RelaxingRetriever` first accepts any of
the required words and then none of them.

4 calls when one hop is enough, and 2 more for each further hop, except that the last allowed hop
needs only 1.

## Agent

`dspy.ReAct` gives the model a tool and lets it decide. The tool, `look_up`, is a complete one-pass
RAG: it searches, writes a short cited answer, and returns only that. The raw passages go into the
shared evidence. The agent's context therefore stays small, even after many lookups.

```text
look_up("Who must give permission to open a generator's engine block?")
    → "The winter lead must give written permission [1]."
look_up("Who is the winter lead?")
    → "Ilse Marten is the winter lead [7]."
submit("Ilse Marten, the winter lead ... [1][7]")
```

6 calls here: parse, three turns of the agent, and one answer inside each lookup.

## Multi-hop or agent?

Both solved every question of the first handbook. The difference is control.

| | Multi-hop | Agent |
|---|---|---|
| The loop is written in | Python | the model's decisions |
| Cost | bounded and easy to predict | varies, only the turns are limited |
| Debugging | each step has a fixed place | read the history |
| A new ability needs | a new step in the code | a new tool |
| The answer can be streamed | yes | no, only the progress |

Start with multi-hop when all questions have the same shape. Use the agent when they do not, or
when there are several different tools to choose from.
