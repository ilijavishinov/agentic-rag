// What all pages share: the panel with the steps of an answer, and small helpers.
// Never uses innerHTML, because questions, answers and documents can contain anything.

export const $ = (id) => document.getElementById(id);

export function add(parent, tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}


const LABELS = {
  original: "Original question", rewritten: "Rewritten question", parts: "Searched as",
  words: "Words", weights: "Weights of the lists", required_words: "Required words",
  only_in: "Only in these documents", candidates: "Candidates", results: "Results",
  need_another_role: "Passages that need another role", not_valid_on_this_day: "Passages that do not count on this day",
  before: "Before", after: "After", sent: "Sent to the model", left_out: "Left out, over the limit",
  neutralized: "Contains text that looked like an order or a tag, made harmless",
  cited: "Cited", removed: "Removed numbers", saved_reply: "Saved reply, not sent again",
  cost_usd: "Cost in dollars", tokens_in: "Tokens in", tokens_out: "Tokens out",
  facts: "Matching facts", offered: "Offered", picked: "Picked", searches: "Next searches",
};
const isEmpty = (value) => value === "" || value == null || (Array.isArray(value) && !value.length);
const asText = (value) =>
  typeof value === "boolean" ? (value ? "yes" : "no")
  : Array.isArray(value) ? value.map(asText).join(", ")
  : typeof value === "object" ? Object.values(value).filter((v) => !isEmpty(v)).map(asText).join(" · ")
  : String(value);

export const duration = (seconds) =>
  seconds >= 0.1 ? `${seconds.toFixed(1)} s` : seconds >= 0.001 ? `${Math.round(seconds * 1000)} ms` : "< 1 ms";

/** One entry of a stage: passages as a table, prompts as text, the rest as a line. */
function showDetail(list, name, value) {
  add(list, "dt", "", LABELS[name] ?? name[0].toUpperCase() + name.slice(1).replaceAll("_", " "));
  const target = add(list, "dd");
  if (name === "prompt" || name === "reply") {
    add(target, "pre", "", value).tabIndex = 0;
  } else if (Array.isArray(value) && value[0]?.source) {
    const table = add(target, "table");
    for (const { number, id, source, score } of value) {
      const row = add(table, "tr");
      if (number) add(row, "td", "", `[${number}]`);
      add(row, "td", "", source).title = id;
      add(row, "td", "", score ?? "");
    }
  } else if (Array.isArray(value)) {
    for (const item of value) add(target, "div", "", asText(item));
  } else {
    target.textContent = asText(value);
  }
}

/** The steps of one answer as a tree. Each step arrives twice: when it starts and when it ends. */
export function createTrace(question) {
  const root = document.createElement("section");
  add(root, "h3", "", question);
  const totals = add(root, "p", "quiet", "Starting…");
  const top = add(root, "ol", "stages");
  const views = new Map();
  const calls = new Map();
  const used = new Set();

  function create(stage) {
    const item = add(views.get(stage.parent)?.children ?? top, "li", "stage");
    item.style.setProperty("--group", `var(--${stage.group})`);
    const details = add(item, "details");
    const summary = add(details, "summary");
    add(summary, "span", "dot");
    add(summary, "span", "name", stage.label);
    const view = {
      item, time: add(summary, "span", "time"), title: add(summary, "span", "title"),
      result: add(summary, "span", "result"), more: add(details, "div", "more"),
      children: add(item, "ol"),
    };
    views.set(stage.id, view);
    return view;
  }
  function update(stage) {
    const view = views.get(stage.id) ?? create(stage);
    view.item.className = `stage ${stage.state}`;
    view.title.textContent = stage.title;
    view.result.textContent = stage.state === "running" ? "" : stage.summary;
    view.time.textContent = stage.state === "running" ? "…" : duration(stage.seconds);
    view.more.replaceChildren();
    add(view.more, "p", "", stage.explanation);
    const list = add(view.more, "dl");
    for (const [name, value] of Object.entries(stage.details)) {
      if (!isEmpty(value)) showDetail(list, name, value);
    }
    if (stage.group === "model") calls.set(stage.id, stage.details); else used.add(stage.label);
    const saved = [...calls.values()].filter((call) => call.saved_reply && "tokens_in" in call).length;
    const tokens = [...calls.values()].reduce((sum, c) => sum + (c.tokens_in ?? 0) + (c.tokens_out ?? 0), 0);
    totals.textContent = `${calls.size} model ${calls.size === 1 ? "call" : "calls"}`
      + (saved ? ` (${saved} saved)` : "") + `, ${tokens.toLocaleString("en")} tokens, ${used.size} techniques`;
  }
  return { root, update };
}

export function showTrace(trace) {
  $("panel-hint").hidden = true;
  $("trace").replaceChildren(trace.root);
}

export function showFeedback(article, traceId, helpful = null) {
  const box = add(article, "div", "feedback");
  const good = add(box, "button", "", "👍 Helpful");
  const bad = add(box, "button", "", "👎 Not helpful");
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  const comment = document.createElement("input");
  comment.placeholder = "What was wrong? (optional, Enter to send)";
  comment.setAttribute("aria-label", "What was wrong?");
  comment.maxLength = 2000;
  comment.hidden = true;
  box.append(comment, status);

  function press(value) {
    good.setAttribute("aria-pressed", value === true);
    bad.setAttribute("aria-pressed", value === false);
  }
  press(helpful);

  async function send(helpful) {
    const response = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace_id: traceId, helpful, comment: helpful ? "" : comment.value }),
    }).catch(() => null);
    status.textContent = response?.ok ? "Saved" : "Could not be saved";
    if (!response?.ok) return;
    press(helpful);
    comment.hidden = helpful;
  }
  good.addEventListener("click", () => send(true));
  bad.addEventListener("click", () => send(false));
  comment.addEventListener("keydown", (event) => { if (event.key === "Enter") send(false); });
}


export async function* readLines(response) {
  let rest = "";
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    const lines = (rest + chunk).split("\n");
    rest = lines.pop();
    yield* lines.filter(Boolean).map((line) => JSON.parse(line));
  }
}

/** Show the steps of an answer that is finished. */
export function openStages(question, stages) {
  const trace = createTrace(question);
  for (const stage of stages) trace.update(stage);
  showTrace(trace);
  $("panel").classList.add("open");
  $("panel").scrollTop = 0;
}

export async function getJson(address) {
  const response = await fetch(address);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error);
  return body;
}

export const moment = (text) => new Date(text).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });

$("show-panel")?.addEventListener("click", () => $("panel").classList.add("open"));
$("hide-panel").addEventListener("click", () => $("panel").classList.remove("open"));
