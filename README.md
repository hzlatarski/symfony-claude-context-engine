# Claude Context Engine — Symfony Edition

**Your AI conversations, project docs, and codebase compile themselves into a searchable, self-healing knowledge base — with semantic retrieval, memory-type filtering, and drift detection baked in.**

A long-term memory system for Claude Code, purpose-built for Symfony projects. Session transcripts, design specs, and live codebase structure flow into a single knowledge store that Claude queries on demand through dedicated MCP tools. Unlike vector-only systems that store everything and hope for the best, this engine **compiles** raw conversations into structured, source-cited articles — and defends that structure against the drift failure modes typical LLM wikis suffer.

**Target stack:** Symfony 7.x, PHP 8.2+, Twig, Stimulus.js, AssetMapper.

**Lineage:** Forked from [coleam00/claude-memory-compiler](https://github.com/coleam00/claude-memory-compiler), itself inspired by [Andrej Karpathy's LLM Knowledge Base](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f). Substantially extended with a Symfony code-intelligence layer, anti-drift hardening, and a semantic retrieval surface inspired by [MemPalace](https://github.com/MemPalace/mempalace) and [thedotmack/claude-mem](https://github.com/thedotmack/claude-mem).

---

## Key Features

- 🖥 **[Web Viewer UI](#web-viewer)** — Read-only FastAPI dashboard at **<http://127.0.0.1:9000>**. One command (`uv run python scripts/viewer.py`), no build step, no auth. Browse articles, daily logs, tool drawer, contradictions, and cost history.
- 🎙 **[Voice-to-enhanced-prompt](#whisper-prompt)** — Mic page at **<http://127.0.0.1:9000/whisper>**. Speak a question; the pipeline transcribes it locally (faster-whisper, CPU), expands it via Haiku query-expansion, retrieves grounding from the knowledge base, and rewrites it into a fully grounded Claude prompt. Three modes: raw, clean, context.
- 🖱 **[WhisperTray](#whisptertray)** — Standalone Windows system-tray dictation app. Global hotkey (customizable) starts recording from any window; a floating pill overlay shows state; on stop, the audio is transcribed and enhanced, then auto-pasted back into the window that was focused before recording started.
- 🧠 **Curated memory, not a grep-pile** — Sessions compile into structured articles with Truth + Timeline format, `[[wikilinks]]`, and `[src:path]` provenance anchors. Human-readable, diffable, Obsidian-compatible.
- 🏷 **Memory type taxonomy** — Every article is a `fact`, `event`, `discovery`, `preference`, `advice`, `decision`, `tension` or `hypothesis`. First-class filter in `search_knowledge` so "only preferences about testing" is one call.
- 🔍 **Hybrid BM25 + vector search** — Two dedicated MCP servers, named after your project folder: `<project>-knowledge` for semantic+lexical retrieval, `<project>-code-intel` for live codebase structure. Fused via Reciprocal Rank Fusion.
- ⚡ **Token-efficient retrieval** — `search_knowledge` returns slim ~220-char snippets; `get_articles([slugs])` batch-fetches full bodies only for the winners. ~10× context savings on multi-hit queries.
- 🛠 **Symfony code intelligence** — Live-parsing MCP tools: `get_codebase_overview`, `get_file_deps`, `get_route_map`, `get_template_graph`, `get_stimulus_map`, `get_hotspots`, `trace_route`, `impact_of_change`, `get_circular_dependencies`. Mtime-cached, sub-second. `trace_route` and `impact_of_change` accept `output_format="mermaid"` for flowchart rendering.
- 👀 **Live file watcher** — `scripts/watch.py` runs alongside the viewer, debounces filesystem events, and incrementally reindexes both knowledge articles and codebase chunks within ~2s of any save. No more "I edited the article and `search_knowledge` still returns the old version" gap.
- 🔗 **Cross-project linked search** — Set `MEMORY_COMPILER_LINKED_PROJECTS=/path/a,/path/b` and pass `include_linked=true` to `search_knowledge` to fan out a single query across multiple project knowledge bases. Results are RRF-merged and tagged with the originating project name.
- 🕮 **[Multi-agent history mining](#multi-agent-history-mining)** — `scripts/import_agent_history.py` reads other agents' transcript stores (Codex `~/.codex/sessions`, other Claude Code projects `~/.claude/projects`) and normalizes each session into ingestible markdown under `knowledge/imported/<agent>/`. Zero LLM cost, idempotent, project-scoped by `cwd`. Closes the blind spot where work done outside *this* Claude Code project never reached the knowledge base. Adapter registry is the extension point for more agents.
- 🪢 **[Wikilink backfill](#wikilink-backfill)** — `scripts/crosslink.py` scans every article for unlinked prose mentions of other articles' titles/aliases and weaves in `[[wikilinks]]` (appended to `### Related Concepts`, graph-safe against the path-based wikilink format). Pure Python, zero LLM cost, dry-run by default. Densifies the graph that feeds `compiled-truth.md` priority scoring, `get_unified_neighbors`, and the Leiden communities.
- 🧭 **[Graph salience](#graph-salience)** — `scripts/salience.py` + the `get_salience` MCP tool rank the unified graph so you can find *what to ask about*: **hubs** (most connected), **brokers** (highest betweenness — removing one disconnects the graph), **bridges** (the *surprising connections*: an edge joining two communities that have almost no other link and whose endpoints share no common neighbour) and **orphans** (articles with degree ≤ 1 that neighbour- and community-based retrieval can never surface). `get_unified_neighbors` and `find_community` both need a node id you already know; this is the tool that gives you one. Pure graph structure, zero LLM cost.
- 📄 **[PDF ingestion](#pdf-ingestion)** — `type: pdf` source groups feed PDFs through the same pipeline as markdown. `pypdf` (plain text, BSD) is included; add `pymupdf4llm` for markdown with headings and tables. It is opt-in because PyMuPDF is AGPL-or-commercial.
- 🗺 **[Graph exports](#graph-exports)** — `scripts/export_graph.py` serializes the unified knowledge graph to GraphML (Gephi/yEd), Neo4j Cypher, a self-contained interactive HTML viewer (vis-network), or raw JSON — for visualization beyond the Obsidian vault and MCP tools.
- 🔁 **[Retrieval-outcome feedback](#retrieval-outcome-feedback)** — the one signal time-based decay can't capture: *was an article useful when retrieved?* The agent marks a retrieval `useful` / `dead_end` / `corrected` via `record_retrieval_outcome`; outcomes are recency-weighted and feed a `WEIGHT_FEEDBACK` axis in priority scoring. `reflect.py` digests them into `LESSONS.md`; contested articles surface in `kb_health`. Backward-compatible — unrated articles score neutral. (Graphify's `save-result`/`reflect`.)
- 💬 **[Inline rationale nodes](#inline-rationale-nodes)** — the call-graph parser lifts `// WHY:` / `// HACK` / `// TODO` / `/** @deprecated */` comments out of `src/**/*.php` and attaches them to the annotated method/class as first-class `note:` graph nodes. Surfaced via `find_rationale` and in `get_file_deps`. Answers "where are the known hacks / deprecations?" and gives `trace_route` the *why* next to the *what*.
- 🧭 **`trace_path(A, B)`** — shortest connection between any two unified-graph nodes (BFS, edge-kind-annotated hops). Answers "how is this symbol related to that article?" — the between-two-nodes complement to `get_unified_neighbors`' one-node radius.
- 🔀 **[Merge-order conflict risk](#merge-order-conflict-risk)** — `merge_order_risk` / `scripts/merge_risk.py`: maps each in-flight branch's changed files into graph communities and flags **direct file conflicts** (git *will* conflict) and **community-overlap coupling** (different files, same semantic cluster) so you know what to merge back-to-back. (Graphify's `prs --conflicts`.)
- 🛡 **Cross-process locking** — Concurrent writers (the file watcher, a `SessionEnd` flush, a manual `ingest.py`) coordinate via `filelock` against per-collection lock files under `knowledge/chroma/active/.locks/`. Compiler, state, migration, and per-session flush transactions have dedicated locks as well.
- ⏸ **Resumable, interruptible ingest** — Per-file content-hash checkpointing makes `ingest.py` crash-safe — re-running skips files whose hash matches the last successful run. Live progress is written to `knowledge/.ingest-status.json` and exposed via the `ingest_status` MCP tool. `ingest_stop` raises a cooperative-cancel flag the next file boundary honors.
- 🩺 **`kb_health` MCP tool** — One-shot diagnostic: collection sizes, articles by memory type, broken `[src:]` anchors, quarantine count, last ingest timestamp. Replaces six manual scripts when you need to know "is the KB healthy?".
- 🌳 **AST-aware code chunking** — PHP and JS files chunk on class/method/function boundaries via tree-sitter, so `search_codebase` hits land on whole units instead of mid-method line slices. Twig and YAML fall back to 150-line windows.
- 📚 **Structured tool drawer** — `PostToolUse` hook writes a JSONL log of every tool call to `knowledge/daily/*.tools.jsonl`. `flush.py` reads it as ground-truth input for Haiku summaries — so daily logs cite real file paths and commands, not reconstructions.
- 🧾 **Zero-loss transcript archive** — `PreCompact` and `SessionEnd` preserve each original Claude JSONL byte-for-byte under the gitignored `knowledge/daily/transcripts/` directory and index message text, tool inputs, tool results, and exact references independently of the lossy daily summary.
- 🧪 **Anti-drift hardening** — Source anchors, confidence decay (90-day half-life), contradiction quarantine, canary questions, skeptical compile prompt, observed-vs-synthesized zones.
- 📉 **O(1) prompt cost** — Priority-scored `compiled-truth.md` keeps session-start context constant from 50 articles to 5,000. Upstream compiler scales linearly.
- 🆓 **Local embeddings, zero API cost** — EmbeddingGemma 2 (ONNX, ~170 MB) for articles and the smaller `all-MiniLM-L6-v2` (~90 MB) for session transcripts and code. Both are downloaded once per machine; after that everything runs offline.
- 💾 **Knowledge in git** — Entire store is plain markdown under `knowledge/`. Check it into your repo; your team shares memory via normal `git pull`.

---

## Why This Exists

Every Claude Code session starts blank. You re-explain the same things — naming conventions, deployment rules, last week's architectural decisions — over and over. Generic "memory" plugins store raw transcripts and hope vector search surfaces the right chunks. That works, until it doesn't: no type filtering, no confidence, no way to tell a firm decision from a passing remark, no way to know when the system has started hallucinating.

This engine takes a different bet. It **compiles** your sessions into structured, human-readable articles with explicit provenance — then layers **semantic retrieval, confidence decay, and drift canaries** on top of that curated foundation. You get the recall benefits of a vector store *and* the reliability of a hand-curated wiki, without hand-curating anything.

---

## What Makes It Valuable

### 1. Two-Layer Knowledge Store

- **Curated articles** (`knowledge/concepts/`) — LLM-compiled Truth + Timeline format, one file per concept, with `[[wikilinks]]` forming a full knowledge graph.
- **Session evidence** (`knowledge/daily/`) — readable daily summaries plus byte-for-byte Claude JSONL archives under `knowledge/daily/transcripts/`. The archives, not the summaries, are the authoritative source for exact words, tool payloads, URLs, and identifiers.

### 2. Symfony Code Intelligence (Dedicated MCP Server)

Six pure-Python parsers plus a tree-sitter call graph expose your live codebase as structured data via the `<project>-code-intel` MCP server. The main tools:

| Tool | What it returns |
|---|---|
| `get_codebase_overview` | File counts by type, routes, templates, Stimulus orphans, top churn hotspots |
| `get_file_deps(path)` | Imports, reverse deps, routes/templates touched, co-change partners |
| `get_route_map(prefix)` | Route → controller → action → template → injected services table |
| `get_template_graph(t)` | Twig inheritance, includes, Stimulus bindings |
| `get_stimulus_map(c)` | Bidirectional JS ↔ Twig map with orphan detection |
| `get_hotspots(top_n)` | Churn-ranked files with ownership and bus-factor scoring |
| `trace_route(method, path, output_format="text", collapse_accessors=True)` | Full call chain a route triggers — controller action down through services, repositories, and rendered templates. Each hop carries a confidence score reflecting how the receiver type was resolved. `collapse_accessors` (default on) folds `\Entity\` getter/setter leaf calls into one summary line per parent so meaningful hops aren't buried. Set `output_format="mermaid"` for a `flowchart TD` rendering. |
| `impact_of_change(file=None, since_ref="HEAD", output_format="text")` | Reverse-walks the call graph from edited lines (parsed from `git diff -U0`) to surface affected HTTP routes **and** Stimulus controllers, risk-scored by hotspot weight. Crosses the JS↔PHP boundary via resolved `fetch()` URLs. Mermaid output mode renders affected routes + reached methods as a two-tier flowchart. |
| `get_circular_dependencies(scope="vendor-excluded", output_format="text")` | Tarjan's SCC over the resolved call graph. Reports cycles (SCCs of size > 1 plus self-loops) sorted by size. `scope` filters to `php`, `js`, `all`, or `vendor-excluded` (default — keeps only `src/...` symbols). |
| `trace_path(from_node, to_node, max_depth=8)` | Shortest connection between two unified-graph nodes via BFS over the undirected projection. Each hop is annotated with the edge kind / relation / confidence. The between-two-nodes complement to `get_unified_neighbors`. |
| `find_rationale(tag=None, query=None)` | Lists inline design-intent comments (`WHY` / `HACK` / `TODO` / `FIXME` / `@deprecated` / …) parsed from `src/**/*.php`, grouped by file with a per-tag count. Filter by exact `tag` and/or a substring `query`. |
| `merge_order_risk(base="main", branches=None)` | Maps each branch's changed files into graph communities. Reports direct file conflicts (same file on 2+ branches) and community-overlap coupling risk (different files, same cluster). Auto-detects branches ahead of `base` when `branches` is omitted. |
| `find_entity(query, entity_type="")` | "Show me every note about X." Fuzzy-matches `query` against **entities** — named things (hosts, project commands, Symfony roles, env vars, URLs, services, paths) lifted from article prose and joined to the notes that name them via `mentions` edges — and lists each match's mentioning notes. Searches minted `entity:` nodes **and** the `class:`/`file:` code nodes that prose service/path mentions folded into; `entity_type` restricts to a single minted type. The `get_unified_neighbors` "show me around X" without needing X's exact node id. |

Runs live. Each file's parse result is kept in the server's memory until that file changes, so a question after an edit re-reads one file, not the project. Git intelligence is written to `knowledge/git-intel.json`; the raw `git log` it comes from is kept in `.cache/` and only extended with the new commits.

#### Confidence-scored call graph

`trace_route` and `impact_of_change` are backed by a tree-sitter call-graph parser that walks `src/**/*.php` and `assets/controllers/**/*_controller.js`. PHP resolution rules:

| Pattern | Confidence |
|---|---|
| Constructor-injected typed properties (promoted or classic) | 1.0 |
| Static calls `Foo::bar()`, `self::`, `parent::` (with `extends`-clause walking) | 1.0 |
| `$this->method()` resolving up the inheritance chain | 1.0 |
| Doctrine `$em->getRepository(X::class)` chained or via local var | 1.0 |
| `$this->render('x.html.twig')` → render edge to `template:...` | 1.0 |
| Typed local var: parameter type or `new X()` assignment | 0.7 |
| Untyped or dynamic dispatch | skipped |

JS resolution rules emit `js:<stimulus-name>::<method>` symbols and resolve `fetch()` calls against the route map: literal URLs at confidence 1.0, template literals (`/api/x/${id}/y`) at 0.7 with `${...}` collapsed to `*` for wildcard matching against route placeholders.

### 3. Knowledge MCP Server (Semantic Retrieval)

A **second** MCP server (`knowledge-compiler`) — separate from the code-intel one on purpose — exposes the knowledge store:

| Tool | What it returns |
|---|---|
| `search_knowledge(query, ..., include_linked=False)` | Semantic search over curated articles with filters for memory `type`, `min_confidence`, `zone`, quarantine state. Returns **slim snippets** (~220 chars), not full bodies. Set `include_linked=True` to also search every project listed in `MEMORY_COMPILER_LINKED_PROJECTS` — hits get a `project` tag. |
| `search_raw_daily(query, date_from, date_to)` | Literal-first plus semantic search over readable daily summaries and byte-for-byte raw transcript chunks. Slim snippets. |
| `get_raw_daily_chunk(chunk_id)` | Fetch the complete unclipped raw chunk returned by `search_raw_daily`. |
| `search_codebase(query, file_type)` | Hybrid BM25 + vector search over indexed source files. PHP and JS are chunked at class/method/function boundaries via tree-sitter (see below); Twig and YAML use 150-line windows. Returns chunked file excerpts with line ranges, plus the source group's `source_description` so the agent learns *when* to consult that file group. |
| `get_article(slug)` | Full markdown + parsed frontmatter for one article |
| `get_articles([slugs])` | Batch-fetch full bodies for multiple slugs in one round trip. Missing slugs return `{slug, error: "not_found"}` so one bad slug doesn't abort the batch. |
| `record_retrieval_outcome(slug, outcome, note="")` | Rate a retrieved article ``useful`` / ``dead_end`` / ``corrected``. Recency-weighted, feeds `compiled-truth.md` priority scoring. The signal confidence-decay can't capture: whether the content was *correct and useful*, not merely *recent*. |
| `list_contradictions()` | Current contradiction-quarantine list |
| `list_sources()` | Source-group catalog: `{file_type, patterns, description, chunk_count}` per group. Use **before** `search_codebase` when you don't know which `file_type` fits — descriptions tell you when to consult each group. Doubles as a freshness check (`chunk_count: 0` for an expected group means the index is stale). |
| `kb_health()` | One-shot diagnostic. Returns `{vector_store, codebase_store, articles{total,by_type}, anchors{broken,articles_missing_anchors}, quarantine, freshness, ingest}`. Use as a CI gate or before answering critical KB questions. |
| `ingest_status()` | Live progress snapshot for the most recent / active `ingest.py` run. Reads `knowledge/.ingest-status.json`. Phases: `idle`, `starting`, `running`, `finished`, `stopped`, `error`. Compare `updated_at` against current time — a stale snapshot during `running` likely means the process crashed silently. |
| `ingest_stop()` | Cooperative halt for a running ingest. The current Sonnet call (if any) finishes and is checkpointed before the run exits — re-running `ingest.py` resumes from the next unprocessed file via the existing hash-based skip logic. |

Backed by **ChromaDB** with two local ONNX embedders: EmbeddingGemma 2 for articles, `all-MiniLM-L6-v2` for daily logs, transcripts and code. Zero API cost; each model is downloaded once. The keyword (BM25) index is built from the article files and saved in `.cache/`, so a new process loads it instead of rebuilding it. `MC_EMBEDDER=minilm` switches articles back to the small model.

**Token-efficient two-step retrieval** — inspired by claude-mem's `search → get_observations` split, `search_knowledge` returns just `{slug, title, snippet, distance, metadata}` (~50–100 tokens per hit) so the agent can scan cheaply and then fetch full bodies only for the winners via `get_article(s)`. Saves ~10× context on multi-hit queries where most matches turn out to be irrelevant.

**AST-based code chunking.** `index_codebase.py` chunks PHP and JS source via tree-sitter so each chunk is a complete `class`, `interface`, `trait`, `enum`, `function`, or `method` — not an arbitrary line window that cuts mid-method. Classes larger than 400 lines split into a header chunk plus one chunk per method; methods larger than 400 lines fall back to 150-line windows so no single chunk grows unbounded. Twig, YAML, and any file where the tree-sitter parser fails or finds no top-level declarations transparently fall through to the line-window chunker. The win: `search_codebase` hits return whole, semantically-coherent units the LLM can reason about, instead of half a method's tail spliced to half another method's head. Idea borrowed from [zilliztech/claude-context](https://github.com/zilliztech/claude-context); their AST-splitter pattern is the only piece of that project that wasn't already covered here.

### 4. Anti-Drift Hardening (Six Defenses)

Typical LLM wikis decay: compilers hallucinate, facts contradict earlier facts, old claims rot without anyone noticing. This engine ships six concrete mitigations out of the box:

| Defense | What it does |
|---|---|
| **Source anchors** | Every Truth bullet carries a `[src:path]` anchor. `lint.py` verifies targets exist; broken anchors become errors. |
| **Confidence decay** | 90-day exponential half-life on the `confidence:` frontmatter field. Unvalidated old claims sink in priority until re-corroborated. |
| **Contradiction quarantine** | `lint.py` writes contradictions to `knowledge/contradictions.json`. Quarantined articles are excluded from `compiled-truth.md` **and** from `search_knowledge` results until `lint --resolve` clears them. |
| **Canary questions** | `canary.py` runs known-answer questions via Haiku and fails loudly if expected substrings stop appearing — early warning for compiler drift. |
| **Skeptical compile prompt** | `compile.py` compares new info against existing Truth on every update, flags contradictions with a `CONTRADICTION:` marker, and appends `### Conflict` subsections instead of silently overwriting. |
| **Observed / Synthesized zones** | `## Truth` splits into `### Observed` (direct extractions, low hallucination risk) and `### Synthesized` (compiler inferences, higher risk, opt-in via `compile_truth.py --synth`). |

### 5. Memory Type Taxonomy

Every article carries a `type:` — one of `fact`, `event`, `discovery`, `preference`, `advice`, `decision`, `tension` (an unresolved conflict) or `hypothesis` (awaiting evidence). Used as a first-class filter in `search_knowledge` so you can ask the agent to surface "only preferences about testing" or "only decisions from the last sprint." Unknown values fail `lint.check_memory_types`.

### 6. Structured Tool Drawer (PostToolUse Capture)

A compact, machine-readable digest of every tool call Claude Code makes during a session, captured live by the `PostToolUse` hook and fed back into the flush pipeline as **ground-truth input for Haiku**. The byte-for-byte transcript archive remains the lossless source.

- **Live capture** — `hooks/post-tool-use.py` fires after every tool invocation, writes one JSONL line to `knowledge/daily/YYYY-MM-DD.tools.jsonl` with `{ts, session_id, tool, input_digest, result_size, ok}`. Pure stdlib, broad-exception-wrapped, ~5s timeout — never breaks the session.
- **Tool-aware digests** — the hook keeps only the load-bearing fields per tool (`file_path` for Edit/Write/Read, `command` for Bash, `pattern`+`path` for Grep, `description`+`subagent_type` for Task, etc.), and caps everything else at 240 chars. The raw transcript still has the full payload if you need it.
- **Ground truth for flush.py** — `flush.py` loads today's drawer filtered by `session_id`, renders a compact ranked summary via `format_tool_events` (tool counts + ranked notable operations with priority tiering), and injects it into the Haiku flush prompt with instructions to trust the tool log over the conversation text when they disagree. Result: flush summaries cite real file paths and commands instead of reconstructing them from transcript prose.
- **Idempotent** — duplicated lines from replayed sessions do no harm; the compile pipeline already de-dupes on content hash.

This closes a hard gap in the upstream compiler: previously, Haiku had to infer "what was done this session" from the conversation text alone, which is lossier than reading the actual tool-call stream. Idea borrowed from [thedotmack/claude-mem](https://github.com/thedotmack/claude-mem)'s `PostToolUse` capture pattern; the drawer format and flush integration are local.

### 7. O(1) Prompt Cost

The upstream compiler dumps every article into every prompt — cost scales linearly with knowledge base size. This fork uses a three-level retrieval pattern:

- **Level 0 (always injected):** `index.md` (map) + `compiled-truth.md` (priority-scored excerpt, default 40KB)
- **Level 1 (on-demand MCP):** `search_knowledge`, `search_raw_daily`, `get_article` — targeted fetches
- **Level 2 (fallback):** Direct `Read` / `Grep` via the agent's built-in tools

Cost stays constant from 50 articles to 5,000.

---

## How It Works

```
                   SESSION LIFECYCLE
                   =================

  ┌─────────────┐  SessionStart hook   ┌──────────────────┐
  │ Claude Code │◄── compiled-truth ───│ session-start.py │
  │   session   │    + index + wip     └──────────────────┘
  └──┬───────┬──┘
     │       │ PostToolUse hook (every tool call)
     │       ▼
     │  ┌───────────────────┐     ┌────────────────────────────┐
     │  │ post-tool-use.py  │────►│ knowledge/daily/            │
     │  └───────────────────┘     │   YYYY-MM-DD.tools.jsonl    │
     │                            │ (structured drawer layer)   │
     │                            └──────────────┬──────────────┘
     │ SessionEnd / PreCompact hook              │
     ▼                                           │
  ┌──────────────┐  background spawn   ┌─────────┴───┐
  │session-end.py│────────────────────►│  flush.py   │
  └──────────────┘  (detached proc)    └──────┬──────┘
                                              │     (loads drawer as
                                              │      ground truth for
                                              │      the Haiku prompt)
                               ┌──────────────┼──────────────┐
                               ▼              ▼              ▼
                        daily log       wip.md        ChromaDB
                       (markdown)    (resume-here)   (verbatim chunks)
                               │
                               │ after 6 PM
                               ▼
                        ┌─────────────┐
                        │  compile.py │──► concepts/*.md ──► ChromaDB
                        └──────┬──────┘    (curated articles)
                               │
                               ▼
                        ┌──────────────────┐
                        │ compile_truth.py │──► compiled-truth.md
                        └──────────────────┘    (zero cost, pure Python)


### Unified Knowledge Graph

Articles, code, and templates live in **one** graph. Article nodes
(`article:concepts/foo`) connect to file nodes (`file:src/Foo.php`) via
their `[src:path]` source anchors, and to other article nodes via
`[[wikilinks]]`. File nodes connect to class nodes via the call graph's
`classes` map, which in turn connect to symbol nodes via `defines` edges
and call other symbols via `call`/`render` edges.

The graph is built by `scripts/unified_graph.py` and cached on the
`ParseCache` (mtime-invalidated against the call graph and every article
file). The `get_unified_neighbors(node_id, depth)` MCP tool exposes
1–3-hop traversal so questions like "what code implements this concept?"
resolve in a single hop instead of chaining `search_knowledge` →
`search_codebase`.

| Edge kind | From → To | Source |
|---|---|---|
| `wikilink` | article → article | `[[target]]` in article body (optional `{relation}`) |
| `cites` | article → file | `[src:src/...]` anchor in article body |
| `contains` | file → class | `parsers.call_graph` `classes` map |
| `defines` | class → symbol | `parsers.call_graph` symbol-to-class link |
| `call` | symbol → symbol | `parsers.call_graph` resolved call edges (carries `confidence`) |
| `render` | symbol → template | `$this->render('...')` calls |

### Semantic Communities

`scripts/communities.py` runs **Leiden modularity optimization** over the
unified graph and partitions it into semantic clusters. Each community
has a deterministic `label` (assembled from member node labels), a
`hub_node` (highest-degree member), and an integer `community_id`. The
partition is cached at `.cache/communities.json` with a sha1
signature over node IDs + edge endpoints — modifying article metadata
that doesn't change structure (e.g., a confidence tweak) doesn't bust
the cache.

Two MCP tools surface the result:

| Tool | Returns |
|---|---|
| `get_communities(min_size=3, top_n=10)` | Ranked list of the largest clusters with sample members |
| `find_community(node_id)` | Which community a node belongs to + its siblings |

Run `compile_truth.py --with-clusters` to inject a `## Concept Clusters`
section at the bottom of `compiled-truth.md` — useful when the
session-start budget can afford the extra ~2KB and you want the model
to see the macro shape of the KB without an explicit tool call.

Communities complement (don't replace) `get_hotspots`: hotspots rank
files by **git churn**, communities rank nodes by **semantic
centrality**. A file can be a churn hotspot but a community periphery
(symptom: high-traffic dumping ground), or a community hub but a churn
cold spot (symptom: stable foundational concept).


                   RETRIEVAL DURING A SESSION
                   ==========================

  session prompt ──► always has: index.md + compiled-truth.md + codebase shape

                ──► on-demand:
                     • search_knowledge(query, type, min_confidence, ...)
                     • search_raw_daily(query, date_range, ...)
                     • get_article(slug)
                     • list_contradictions()
                     • get_codebase_overview / get_file_deps / get_route_map / ...
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full retrieval pipeline and four-store data model.

---

## Quick Start

### One-command install

```bash
git clone https://github.com/hzlatarski/symfony-claude-context-engine.git .claude/memory-compiler
uv run --directory .claude/memory-compiler python install.py
```

`install.py` does everything in one shot:

1. Merges Claude Code hooks into `.claude/settings.json` (idempotent — safe to re-run)
2. Registers two MCP servers in `~/.claude.json`, as `<project>-code-intel` and `<project>-knowledge`
3. Adds a section to your `CLAUDE.md` that tells Claude when to use which tool
4. Copies `sources.yaml.example` → `sources.yaml` (skipped if already present)
5. Offers to link Claude Code's own memory folder as a source
6. Runs initial ingest + ChromaDB vector reindex

After it finishes, edit `sources.yaml` to point at your project's docs and specs, then open Claude Code — the hooks fire automatically on the next session.

To refresh only steps 1–3, for example after an upgrade, run `python install.py --config-only`. It repairs commands that older versions of the installer wrote and leaves your own changes alone. If a settings file is not valid JSON, the installer stops and changes nothing.

#### VS Code: run setup from the Task Runner

If you use VS Code, the repo includes a `.vscode/tasks.json` that exposes the installer as a runnable task. After cloning:

1. Open the Command Palette → **Tasks: Run Task**
2. Select **Setup Claude Context Engine**

This runs the same `install.py` command in the integrated terminal — no manual typing required.

### Browse the dashboard

```bash
uv run --directory .claude/memory-compiler python scripts/viewer.py
# → http://127.0.0.1:9000
```

### Manual setup (advanced)

If you prefer to run steps individually or need to integrate into an existing `.claude/settings.json` by hand:

<details>
<summary>Expand manual steps</summary>

#### 1. Clone and sync deps

```bash
git clone https://github.com/hzlatarski/symfony-claude-context-engine.git .claude/memory-compiler
cd .claude/memory-compiler
uv sync
```

#### 2. Configure hooks

Merge into your project's `.claude/settings.json`:

```json
{
  "hooks": {
    "SessionStart": [{"matcher": "", "hooks": [{"type": "command", "command": "cd \"${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler\" && unset VIRTUAL_ENV && \".venv/Scripts/python.exe\" hooks/session-start.py", "timeout": 15}]}],
    "UserPromptSubmit": [{"matcher": "", "hooks": [{"type": "command", "command": "cd \"${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler\" && unset VIRTUAL_ENV && \".venv/Scripts/python.exe\" hooks/user-prompt-submit.py", "timeout": 12}]}],
    "PreCompact": [{"matcher": "", "hooks": [{"type": "command", "command": "cd \"${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler\" && unset VIRTUAL_ENV && \".venv/Scripts/python.exe\" hooks/pre-compact.py", "timeout": 10}]}],
    "SessionEnd": [{"matcher": "", "hooks": [{"type": "command", "command": "cd \"${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler\" && unset VIRTUAL_ENV && \".venv/Scripts/python.exe\" hooks/session-end.py", "timeout": 10}]}],
    "PostToolUse": [{"matcher": "", "hooks": [{"type": "command", "command": "cd \"${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler\" && unset VIRTUAL_ENV && \".venv/Scripts/python.exe\" hooks/post-tool-use.py", "timeout": 5}]}]
  }
}
```

On macOS and Linux the interpreter is `.venv/bin/python`. Do not write `uv run` here: hooks run in a shell that often cannot find `uv`, and a hook that fails says nothing.

`UserPromptSubmit` adds matching articles and code facts to a prompt that names a file, route or class, or asks why something is the way it is. `PostToolUse` fires after every tool call Claude Code makes and writes a structured JSONL drawer (`knowledge/daily/YYYY-MM-DD.tools.jsonl`) that `flush.py` later reads as ground-truth input for the Haiku flush summary — see "Structured Tool Drawer" above.

#### 3. Register MCP servers

Merge into the `mcpServers` object of `~/.claude.json`, with absolute paths:

```json
{
  "mcpServers": {
    "myproject-code-intel": {
      "command": "/abs/path/.claude/memory-compiler/.venv/Scripts/python.exe",
      "args": ["/abs/path/.claude/memory-compiler/scripts/mcp_server.py"]
    },
    "myproject-knowledge": {
      "command": "/abs/path/.claude/memory-compiler/.venv/Scripts/python.exe",
      "args": ["/abs/path/.claude/memory-compiler/scripts/knowledge_mcp_server.py"]
    }
  }
}
```

The session-start hook tells Claude these tool names. They are built from the project folder's name: `MyProject` → `myproject`, `My Project` → `my-project`.

#### 4. Seed knowledge and build the vector index

```bash
cp sources.yaml.example sources.yaml
# Edit sources.yaml to point at your project's docs / specs / memories

uv run python scripts/ingest.py           # compile source files into articles
uv run python scripts/reindex.py --all    # backfill ChromaDB
```

#### 5. Use it

Sessions accumulate automatically. Ask Claude to "search the knowledge base for X" and watch it call `search_knowledge`. After any doubt, verify with `search_raw_daily` or read the compiled article directly with `get_article`.

</details>

See [Web Viewer](#web-viewer) below for everything the dashboard shows.

---

## Web Viewer

A read-only FastAPI dashboard over the knowledge store. One command, no build step, no auth, bound to localhost.

```bash
uv run python scripts/viewer.py
# → http://127.0.0.1:9000
```

| Route | What it shows |
|---|---|
| `/` | Overview: article counts, quarantine status, today's tool calls, today's flush cost, memory-type histogram, recently updated articles |
| `/articles` | Filterable article list — by memory type, min confidence, quarantine mode (hide/only/all), and substring search |
| `/articles/{slug}` | Single article with frontmatter badges, rendered markdown, `[[wikilinks]]` rewritten to internal links, raw-markdown drawer |
| `/daily` & `/daily/{date}` | Daily log index + rendered detail |
| `/tools` & `/tools/{date}` | Per-day tool-drawer browser with event counts, error counts, and per-event table |
| `/contradictions` | Current quarantine list |
| `/stats` | Chroma collection sizes, recent 20 flush records with per-session costs |

**Design notes.** Dark "tactical" theme — a single-accent tinted dark palette. Memory-type tinting (`fact` blue, `event` amber, `discovery` purple, `preference` pink, `advice` teal, `decision` red) is driven by a single `type_colors` Jinja global so nav chips, badges, and card borders stay in sync — the type-tinted card border idea is borrowed from [thedotmack/claude-mem](https://github.com/thedotmack/claude-mem)'s React viewer. Read-only on principle: no page writes to the knowledge base. The two whisper endpoints accept a POST and start a model run. Binding to `127.0.0.1` (not `0.0.0.0`) keeps the LAN out, and requests that come from another web site in your browser are refused (Host and Origin checks). The default port is `9000`; set `VIEWER_PORT` to change it.

---

## whisper-prompt

A voice-to-enhanced-prompt pipeline baked into the Web Viewer. Speak a question; the pipeline transcribes it locally, expands it into multi-angle search queries, retrieves grounding from the knowledge base, and rewrites your words into a precise, citation-grounded Claude prompt.

```bash
uv run python scripts/viewer.py
# → http://127.0.0.1:9000/whisper
```

### How it works

```
Mic → faster-whisper (CPU) → Haiku query expansion
    → parallel BM25+vector retrieval (articles / code / daily)
    → RRF merge → Sonnet context-grounded rewrite → enhanced prompt + citations
```

1. **Transcribe** — faster-whisper runs fully local (no API call). Model is pre-warmed at viewer startup so the first request has no cold-start penalty.
2. **Expand** — Haiku decomposes the transcript into 3–5 targeted sub-queries (articles, code, daily scopes).
3. **Retrieve** — parallel BM25 + vector searches across the selected scopes; results merged via Reciprocal Rank Fusion.
4. **Context** — Sonnet rewrites the transcript into a complete, grounded prompt with inline `[[wikilink]]` citations.

### Modes

| Mode | What it produces |
|------|-----------------|
| **raw** | Your transcript, unchanged — no AI, no rephrasing. Fastest. |
| **clean** | Fix grammar and remove filler words. One quick Haiku call. |
| **context** | Full Sonnet rewrite grounded in retrieved knowledge — default. |

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Space` | Toggle recording |
| `Cmd/Ctrl+Enter` | Copy enhanced prompt |
| `Cmd/Ctrl+R` | Re-enhance with current scope |
| `1` / `2` / `3` | Switch mode (raw / clean / context) |

### Scope override

After transcription, toggle the **articles**, **code**, and **daily** scope chips to re-run retrieval against only the stores you care about. Pressing **Regenerate** re-calls `/api/whisper/re-enhance` with the cached transcript and new scope — no re-transcription.

### Configuration

| Env var | Default | Purpose |
|---------|---------|---------|
| `MEMORY_COMPILER_MODEL_EXPAND` | `claude-haiku-4-5-20251001` | Used for query expansion |
| `MEMORY_COMPILER_MODEL_CLEAN` | `claude-haiku-4-5-20251001` | Used for the `clean` mode |
| `MEMORY_COMPILER_MODEL_REWRITE` | `claude-sonnet-4-6` | Used for context-grounded rewrite |
| `WHISPER_MODEL_SIZE` | `base` | faster-whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`) |

### Cost per utterance

| Step | Model | Typical cost |
|------|-------|-------------|
| Transcription | local (CPU) | **$0.00** |
| Query expansion | Haiku | ~$0.001 |
| Context-grounded rewrite | Sonnet | ~$0.01–0.03 |
| **Total** | | **~$0.01–0.03** |

### Drift canary

`canary.py` includes a dedicated whisper pipeline canary (`whisper:tailwind-rebuild`) that feeds a pre-canned transcript through the context-grounded rewrite and asserts the result cites the expected command strings from the feedback memory. Run automatically when you run `uv run python scripts/canary.py` without `--id`.

---

## WhisperTray

A standalone Windows system-tray dictation app that pairs with the same `whisper.orchestrator` pipeline used by the web viewer's mic page. Press a global hotkey from any application, speak, press stop — the result is transcribed, enhanced, and auto-pasted back into the window you were in before recording started.

```bash
uv run python whisper_tray/main.py
```

### How it works

1. **Global hotkey** — `HotkeyListener` (pynput) fires from any focused window, regardless of which app is in front.
2. **HWND capture** — at the moment recording begins, `GetForegroundWindow()` saves the target window handle before the pill overlay can steal focus.
3. **Pill overlay** — a frameless topmost `tk.Toplevel` appears at the bottom of the screen showing a live waveform while you speak and a spinner while it works, with a mode selector and stop, cancel and quit buttons. Cancel also stops a result that is still being prepared from being pasted.
4. **Transcribe + enhance** — audio is handed to `whisper.orchestrator.enhance_from_audio()` in a thread pool; the same Haiku/Sonnet pipeline used by the mic page runs in the background.
5. **Auto-paste** — `injector.py` copies the result to the clipboard, calls `SetForegroundWindow(hwnd)` to restore the original window's focus, then fires `Ctrl+V`.

> **Usage tip:** Place your cursor in the target input (chat box, editor, etc.) *before* pressing the hotkey — the destination window is locked in at that moment. You do not need to click back after speaking; focus is restored automatically.

### Modes

| Mode | Pipeline | Cost |
|------|----------|------|
| **raw** | Transcript only — no AI call | $0.00 |
| **clean** | Haiku grammar fix + filler removal | ~$0.001 |
| **context** | Expand → retrieve KB → Sonnet grounded rewrite | ~$0.01–0.03 |

The mode can be changed per-recording from the pill overlay (radio buttons) or locked globally in Settings.

### Settings

Open Settings from the system tray icon. Options:

| Setting | Default | Notes |
|---------|---------|-------|
| Hotkey | `<ctrl>+<cmd>` | Click "Record…" to capture any combo |
| Hotkey mode | `click_toggle` | `click_toggle` = press once to start, again to stop; `hold` = hold to record |
| Enhancement mode | `context` | `raw` / `clean` / `context` |
| Mode lock | off | Hides the per-recording mode selector on the pill |
| Auto-paste | on | Ctrl+V into the source window after enhance |
| Microphone | Auto-detect | Choose any input device by name |
| Language | Auto-detect | Pass language hint to faster-whisper |
| Launch with Windows | off | Writes a `HKCU\...\Run` registry key |

Settings persist to `~/.whisper-tray/settings.json`.

### First-run wizard

On first launch (no `settings.json` found), a setup wizard prompts for the hotkey and auto-paste preference, then writes `settings.json` and starts the listener.

### Installation

```bash
# From the memory-compiler root:
uv sync
uv run python whisper_tray/main.py
```

Requires the same `uv` environment as the rest of the project. No separate install step — all deps are already in `pyproject.toml` (`pystray`, `pynput`, `sounddevice`, `pyautogui`, `pyperclip`, `Pillow`).

### Running tests

```bash
uv run pytest tests/whisper_tray/ -v
```

---

## Key Commands

```bash
# Knowledge pipeline
uv run python scripts/compile.py               # compile daily logs → articles
uv run python scripts/import_agent_history.py --agent all   # mine Codex/Claude history → knowledge/imported/
uv run python scripts/crosslink.py             # preview wikilink backfill (add --apply to write)
uv run python scripts/reflect.py               # aggregate retrieval feedback → knowledge/LESSONS.md (--dry-run to preview)
uv run python scripts/salience.py              # rank the graph → knowledge/SALIENCE.md (--dry-run, --top-n, --scope)
uv run python scripts/export_graph.py --format graphml      # export unified graph (graphml|cypher|html|json)
uv run python scripts/ingest.py                # compile source files → articles
uv run python scripts/ingest.py --all          # force re-ingest (per-file hash checkpoint still saves rerun cost)
uv run python scripts/ingest.py --source notes --file a.md  # only this file of the group (repeat --file for more)
uv run python scripts/compile_truth.py         # regenerate compiled-truth.md (pure Python)
uv run python scripts/query.py "question"      # ask the KB (uses Sonnet)

# Vector store
uv run python scripts/reindex.py               # incremental (hash-based)
uv run python scripts/reindex.py --all         # force full rebuild
uv run python scripts/reindex.py --articles-only
uv run python scripts/reindex.py --daily-only

# Archive/index historical Claude sessions (all, or selected IDs)
uv run python scripts/backfill_transcripts.py
uv run python scripts/backfill_transcripts.py --session <session-id> --session <session-id>

# Live watcher (run alongside viewer.py — auto-reindexes on file change, ~2s debounce)
uv run python scripts/watch.py                 # foreground; Ctrl-C to stop
uv run python scripts/watch.py --quiet         # WARNING-level logging

# Drift detection & quality
uv run python scripts/lint.py                  # full lint (structural + contradictions)
uv run python scripts/lint.py --structural-only
uv run python scripts/lint.py --resolve        # clear contradiction quarantine
uv run python scripts/canary.py                # run drift canaries
uv run python scripts/canary.py --dry-run      # list canaries without running
```

---

## Configuration

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `MEMORY_COMPILER_DISABLED_HOOKS` | _(unset)_ | Disable hooks: `all` or comma-separated (`session-start,session-end,pre-compact`) |
| `MEMORY_COMPILER_MODEL_FLUSH` | `claude-haiku-4-5-20251001` | Model for session flush (cheap) |
| `MEMORY_COMPILER_MODEL_COMPILE` | `claude-sonnet-4-6` | Model for daily-log compilation |
| `MEMORY_COMPILER_MODEL_INGEST` | `claude-sonnet-4-6` | Model for source-file ingestion |
| `MEMORY_COMPILER_MODEL_QUERY` | `claude-sonnet-4-6` | Model for interactive queries |
| `MEMORY_COMPILER_MODEL_CANARY` | `claude-haiku-4-5-20251001` | Model for drift canary checks |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | `95` | Set to `50` to compact earlier in long sessions |
| `MEMORY_COMPILER_LINKED_PROJECTS` | _(unset)_ | Comma-separated absolute paths to other Symfony project roots whose `knowledge/chroma/active/` collections should be searchable via `search_knowledge(..., include_linked=True)`. A legacy-only `knowledge/chroma/` store is migrated under a lock; ambiguous mixed layouts fail loudly. Non-existent paths are skipped. |
| `MEMORY_COMPILER_EXTRA_EXTENSIONS` | _(unset)_ | Comma-separated file extensions (each with leading dot — e.g. `.dist,.neon`) that the codebase indexer should also pick up. Each extension becomes its own `file_type`; globs are scoped to `src/`, `assets/`, `templates/`, `config/` so vendor trees aren't walked. Files are indexed as plaintext (no AST chunking). |

### `sources.yaml`

See `sources.yaml.example`. Each source group has an `id`, `type` (`markdown` or [`pdf`](#pdf-ingestion)), glob `include` / `exclude` patterns, a category tag, and a description.

`strict_proof: true` (optional, off by default) accepts a source as ingested only when an **Observed** claim cites it. A citation in the frontmatter, the timeline, a Synthesized claim or `log.md` is then not enough; one repair run is started to add it. Files that were ingested before you set it are not checked again; `ingest.py --all` does that. Use it when another program finds or removes notes by the source they cite. It is on by itself in a `sources.yaml` that RecordIt wrote.

### Article Format

```markdown
---
title: "Concept Name"
type: fact              # fact|event|discovery|preference|advice|decision
confidence: 0.85
sources:
  - "daily/2026-04-01.md"
created: 2026-04-01
updated: 2026-04-03
---

## Truth

### Observed

- Fact A from source [src:daily/2026-04-01.md]
- Fact B corroborated by two sources [src:daily/2026-04-01.md] [src:daily/2026-04-03.md]

### Synthesized

- Inferred pattern: A + B together imply X [src:daily/2026-04-01.md]

### Related Concepts

- [[concepts/related-concept]] — how it connects (one line)

---

## Timeline

### 2026-04-01 | daily/2026-04-01.md
- Initial discovery during project setup
- Decided to use X approach because Y
```

See [AGENTS.md](AGENTS.md) for the complete schema and schema rules.

---

## Cost

> **Subscription-only billing.** All LLM operations in this engine run through your Claude Code subscription (Pro / Max / Team / Enterprise). No `ANTHROPIC_API_KEY` is required, and no API credits are ever charged. Even if an API key is present in your shell environment (e.g., exported from another project's `.env.local`), every LLM subprocess call actively strips it before execution — subscription routing is guaranteed by the code, not by accident.

| Operation | Model | Cost | When |
|---|---|---|---|
| Session flush | Haiku | ~$0.005-0.02 | Every session end (automatic) |
| Daily compilation | Sonnet | ~$0.20-0.60 | After 6 PM (automatic) |
| Source ingestion | Sonnet | ~$0.20-0.60/file | Manual |
| Compiled truth | _pure Python_ | **$0.00** | After every compile/ingest |
| Structural lint | _pure Python_ | **$0.00** | Manual |
| Contradiction lint | Sonnet | ~$0.15-0.25 | Manual |
| Canary drift check | Haiku | ~$0.05-0.20 | Manual/scheduled |
| Query | Sonnet | ~$0.15-0.40 | Manual |
| **Vector store** | _local ONNX_ | **$0.00** | Always |

Typical automatic cost: **$0.25-0.75 per day** for 10-15 sessions.

### Why Costs Are Stable

The upstream `claude-memory-compiler` dumps all existing wiki articles into every compile/ingest prompt — costs grow linearly with knowledge-base size. This fork fixes that with the three-level retrieval pattern: `index.md` (always, tiny) + `compiled-truth.md` (always, fixed budget) + on-demand `search_knowledge` / `get_article`. Cost per operation is approximately constant from 50 articles to 5,000.

---

## What Makes This Different From MemPalace

MemPalace's thesis is "store everything verbatim, let vector search sort it out." This engine agrees that verbatim matters — that's the drawer layer — but it also believes **curated structure is worth the LLM cost**. The result:

| | MemPalace | This engine |
|---|---|---|
| Storage | Verbatim drawers in ChromaDB | Verbatim daily chunks **and** compiled concept articles |
| Curation | None — LLM extraction rejected on principle | LLM compiles, with anti-drift defenses |
| Retrieval | Semantic search only | Semantic search **plus** priority-scored compiled-truth **plus** knowledge graph wikilinks |
| Drift detection | Fact-checker not wired up | Canaries, confidence decay, contradiction quarantine, skeptical compile prompt |
| Code awareness | Domain-agnostic | Dedicated Symfony code-intel MCP server |
| Metadata filters | Wing/room/hall metadata | Memory type, confidence, zone, quarantine state |
| Cost | ~$0 runtime | ~$0.25-0.75/day automatic |

Neither approach is "right" — they're different tradeoffs. This engine is the tool you want when your knowledge base must **read like documentation**, not like a grep-pile.

---

## Obsidian Integration

The knowledge base is pure markdown with `[[wikilinks]]`. Point an Obsidian vault at `knowledge/` for graph view, backlinks, and search alongside the MCP tools.

---

## Cross-Project Linked Search

If you maintain multiple Symfony projects with their own knowledge bases, point them at each other so a single query can answer "have we hit this before *anywhere*?":

```bash
export MEMORY_COMPILER_LINKED_PROJECTS=/c/wamp64/www/ManilvaHandyMan,/c/wamp64/www/eintollesfest
```

Then call `search_knowledge` with `include_linked=true`:

```jsonc
// agent → knowledge-compiler MCP
search_knowledge {
  "query": "Tailwind v4 rebuild after CSS changes",
  "include_linked": true,
  "limit": 5
}
```

Each linked project is searched in parallel (vector-only — cross-process BM25 isn't exposed) and merged into the local results via Reciprocal Rank Fusion. Hits are tagged with a `project` field — `"<local>"` for the current project, otherwise the linked project's directory name. Non-existent paths are silently skipped at search time, so a stale `LINKED_PROJECTS` won't break the call.

**Constraints.** Each linked project is asked with the model its article index was built with: EmbeddingGemma 2, or MiniLM for an index that was not rebuilt yet. Cross-process BM25 indexes are intentionally not exposed: vector recall is good enough for the "have we seen this elsewhere?" use case, and a shared BM25 corpus would require either a remote service or a tighter coupling between projects than the env-var contract justifies.

---

## Multi-Agent History Mining

The hooks capture *this* Claude Code project's sessions automatically. Work you do through **other** agents — Codex, or Claude Code in a different project — never reaches the knowledge base. `import_agent_history.py` closes that gap.

```bash
uv run python scripts/import_agent_history.py --agent all          # this project's sessions only
uv run python scripts/import_agent_history.py --agent codex --project all   # every project Codex touched
uv run python scripts/import_agent_history.py --agent claude --since 2026-06-01 --dry-run
```

It reads each agent's transcript store, parses sessions into a normalized model, and writes one markdown file per session to `knowledge/imported/<agent>/<date>-<short-id>.md` with `type: event` frontmatter. **Zero LLM cost** (pure parsing) and **idempotent** (re-runs skip files whose content is unchanged). By default only sessions whose `cwd` matches the current project are imported; `--project all` lifts that filter.

| Agent | Store | Format |
|---|---|---|
| `codex` | `~/.codex/sessions/**/rollout-*.jsonl` | `session_meta` + `response_item` JSONL; user/assistant messages kept, `developer`/tool items dropped |
| `claude` | `~/.claude/projects/<encoded>/*.jsonl` | message lines kept; `queue-operation`, hook attachments, and tool-only lines dropped |

The imported files are picked up by the `imported-agent-history` source group in `sources.yaml` — run `ingest.py` afterward and the sessions compile into articles like any other source.

**Extending to a new agent** (e.g. Hermes — not shipped, format unconfirmed): add `scripts/agent_adapters/<agent>.py` exposing `parse(lines) -> AgentSession`, `default_store()`, and a `glob`, then register it in `agent_adapters/__init__.py`. The CLI's `--agent` choices and `--agent all` read from the registry — no other code changes.

---

## Wikilink Backfill

`crosslink.py` is a pure-Python, zero-cost pass that densifies the knowledge graph. It scans every article body for **unlinked prose mentions** of other articles' titles or aliases and adds the missing `[[wikilinks]]`.

```bash
uv run python scripts/crosslink.py            # dry-run preview (default)
uv run python scripts/crosslink.py --apply    # write changes
```

Because this repo's wikilink syntax is **path-based** (`[[concepts/foo]]`) and does not support `[[slug|display]]` pipe aliases (a pipe would corrupt the graph node id), the pass does **not** rewrite prose inline. Instead, when article A mentions article B it appends `[[B-slug]]` to A's `### Related Concepts` section (creating the section under `## Truth` if absent). Matching is deliberately conservative — case-insensitive whole-word, titles/aliases longer than three characters, longest-first, and never inside frontmatter, fenced or inline code, existing wikilinks, or markdown links. It never links an article to itself or duplicates an existing link.

A denser graph directly improves `compiled-truth.md` priority scoring (cross-linkedness is a weight), `get_unified_neighbors` traversal, and Leiden community detection.

---

## Graph Salience

`get_unified_neighbors`, `find_community` and `trace_path` all require a node id you already know. Nothing told you which node was worth asking about. `salience.py` ranks the graph four ways:

```bash
uv run python scripts/salience.py                      # → knowledge/SALIENCE.md
uv run python scripts/salience.py --dry-run --top-n 20 # print instead
uv run python scripts/salience.py --scope article      # articles only
```

```jsonc
// agent → symfony-code-intel MCP
get_salience { "kind": "bridges", "scope": "article", "top_n": 10 }
```

| Ranking | Measure | Answers |
|---|---|---|
| **Hubs** | degree | What does this knowledge base mostly talk about? |
| **Brokers** | betweenness centrality | Which nodes are load-bearing? Removing one disconnects parts of the graph. A broker need not be a hub — few links, but they are the only links. |
| **Bridges** | `surprise` = edge betweenness ÷ deg(u)·deg(v) | **The surprising connections.** An edge joining two communities that have almost no other link, whose endpoints share no common neighbour. Nothing else in the graph implies it. |
| **Orphans** | degree ≤ 1 | Which articles did the compiler write that nothing links to? Neighbour- and community-based retrieval can never reach them. |

Centrality is computed over the **whole** graph and only *presented* per scope — an article's brokerage often runs through the code it cites, so filtering the graph to articles first would change every number.

Three things do the real work in **Bridges**, each added because the version before it produced garbage on the real graph:

- **No common neighbour.** A triangle-closing edge is corroborated by the rest of the graph, not surprising.
- **A community-density ceiling**, per section. Ranked on raw edge betweenness the list is swamped by universal sinks: `EntityManagerInterface::flush` has degree 277, its callers never call each other, and Leiden puts each in its own cluster — so *every call to flush* scored as a high-betweenness, zero-shared-neighbour, cross-community edge. Those are the least surprising links in the codebase. The ceilings differ by section (`code` 1, `article` 3) because the two graphs have very different densities: the article bucket is empty at 1, since `crosslink.py` deliberately densifies it. Override with `--max-pair-edges`.
- **Degree normalization** — the ranking itself. `surprise = edge betweenness ÷ deg(u)·deg(v)`: traffic carried, divided by the configuration-model expectation that the edge exists at all. The community ceiling turned out to be only a *proxy* for "don't rank utilities" — it depends on where Leiden happens to cut, and deduplicating parallel edges was enough to let `flush` back in. This is the property stated directly, and it is scale-free, so no threshold needs tuning per project.

Zero LLM cost. Cached at `.cache/salience.json`, invalidated automatically when the graph changes or the ranking logic is revised.

---

## Entity Cross-Referencing

`crosslink.py` links articles to each other by **title**; `[src:]` anchors link articles to **code**. Neither links by the *thing named inside the prose* — so twenty notes that all mention prod host `65.21.4.203`, role `ROLE_ADMIN`, or command `app:content:narrate` shared no edge. Entity extraction closes that gap.

`scripts/entities.py` lifts a **small, closed, high-precision vocabulary** of named things out of article prose — `host` (IPv4), `command` (`app:*` console namespace), `role` (`ROLE_*`), `envvar` (SCREAMING_SNAKE with an env-var suffix), `url`, `path`, `service` (PascalCase `…Service`/`…Repository`/…). `unified_graph.build()` mints each as an `entity:<type>/<value>` node and joins the articles that name it via `mentions` edges. It is **build-time only** — the exact pattern as `note:` rationale nodes, so **no article file is ever written**. A prose `path`/`service` that matches an existing `file:`/`class:` node **folds into it** instead of minting a parallel node, so a note links straight to the real code through a shared name.

Matching reuses `crosslink.mask_non_prose` (plus a `[src:]`-anchor mask), so entities are never counted inside frontmatter, code fences, inline code, existing links, or citation anchors. Precision is deliberately favoured over recall — a suffixless real env var is missed rather than let non-env constants in.

```bash
uv run python scripts/entities.py            # dry-run report: what named things the KB talks about
uv run python scripts/entities.py --min 2    # only entities cross-referenced across >= 2 notes
uv run python scripts/entities.py --type host
```

Two ways to query the result — no new tool needed for the first:

```jsonc
// agent → symfony-code-intel MCP
get_unified_neighbors { "node_id": "entity:host/65.21.4.203" }   // full radius around a known entity
find_entity          { "query": "65.21", "entity_type": "host" } // fuzzy "show me every note about X"
```

`get_salience` and `find_community` pick entity nodes up for free — a much-mentioned entity ranks as a hub. Because entity nodes are rebuilt from prose on every graph build (mtime-cached), they **self-heal**: an entity vanishes the moment the last note naming it is edited away. Idea adapted from [openaleph/openaleph](https://github.com/openaleph/openaleph)'s FollowTheMoney entity resolution, scoped to a closed vocabulary. Pure Python, zero LLM cost. Design + provenance: [ENTITY-EXTRACTION-PLAN.md](ENTITY-EXTRACTION-PLAN.md).

---

## PDF Ingestion

The ingest pipeline was markdown-only, so any PDF in a project — compliance docs, customer curricula, specs delivered as PDF, papers — was invisible to the knowledge base. A `type: pdf` source group closes that:

```yaml
- id: external-pdfs
  type: pdf
  include:
    - "sources/pdfs/*.pdf"
  category: research
  description: "Research papers and PDF documents"
```

A PDF becomes text and everything downstream — dedup pre-flight, the ingest prompt, `[src:]` anchors, per-file hash checkpointing — works unchanged. There is no second retrieval stack and no API call.

**Two extractors.** `pypdf` is installed with the compiler. `pymupdf4llm` gives better text but stays opt-in: this project is MIT and PyMuPDF is AGPL-or-commercial.

| Library | Output | Licence |
|---|---|---|
| `pymupdf4llm` | markdown with headings and tables | AGPL-3.0 (or commercial) |
| `pypdf` | plain text | BSD, pure Python |

```bash
uv add pymupdf4llm    # optional, used instead of pypdf when present
```

The best available is selected automatically; with neither installed (an environment that was not synced) you get an error naming both, not a silent empty ingest.

**Two guards**, because both failure modes are silent and expensive:

- **Character budget** — `ingest.py` inlines the extracted text into a prompt that already carries AGENTS.md, the wiki index and compiled truth. An unbounded 300-page PDF blows the context window and fails opaquely. Content is truncated at a page boundary with a visible `[TRUNCATED]` notice; raise `MEMORY_COMPILER_PDF_MAX_CHARS` (default 120,000) to take more.
- **Empty extraction** — a scanned, image-only PDF yields no text. That raises, rather than ingesting an empty document, because an empty ingest looks exactly like a successful one. OCR the file first.

Provenance (`extractor`, `pages`, `pages_extracted`, `truncated`) is attached to the document's frontmatter.

---

## Graph Exports

The unified graph (articles + call graph + `[src:]` citations) is reachable via MCP tools and an Obsidian vault, but sometimes you want it in an external tool. `export_graph.py` serializes it.

```bash
uv run python scripts/export_graph.py --format graphml   # → knowledge/exports/graph.graphml (Gephi / yEd)
uv run python scripts/export_graph.py --format cypher     # → Neo4j CREATE/MERGE statements
uv run python scripts/export_graph.py --format html       # → self-contained interactive viewer (vis-network)
uv run python scripts/export_graph.py --format json       # → raw {nodes, edges}
uv run python scripts/export_graph.py --format html --out /tmp/brain.html
```

| Format | Consumer | Notes |
|---|---|---|
| `graphml` | Gephi, yEd, NetworkX | Valid GraphML XML; node attrs `label`/`kind`/`type`/`confidence`, edge attrs `kind`/`confidence`/`relation`; all values XML-escaped |
| `cypher` | Neo4j | `MERGE` per node + per relationship; idempotent re-import; string values escaped |
| `html` | Any browser | Single self-contained file, force-directed layout, nodes colored by `kind`; loads `vis-network` from CDN |
| `json` | Anything | Pretty-printed `{nodes, edges}` — the same dict the MCP graph tools traverse |

Default output lives under `knowledge/exports/` (created on first run).

---

## Retrieval-Outcome Feedback

Confidence decay answers "is this article *old*?" — it can't answer "is this article *any good*?". Two articles updated the same day rank identically even if one has proven correct a dozen times and the other keeps getting corrected. This loop closes that gap.

```jsonc
// After using an article, the agent rates it (knowledge-compiler MCP):
record_retrieval_outcome { "slug": "concepts/tailwind-rebuild", "outcome": "useful" }
record_retrieval_outcome { "slug": "concepts/stale-deploy-path", "outcome": "corrected",
                           "note": "prod moved to /var/projects — article still says /srv" }
```

- **Outcomes** — `useful` (correct + load-bearing), `dead_end` (retrieved but unhelpful), `corrected` (was wrong — the strongest negative).
- **Recency-weighted** — each event carries a timestamp and decays with a 45-day half-life, so a fix silently promotes an article out of the contested set as its recent ratings turn positive.
- **Feeds priority scoring** — a new `WEIGHT_FEEDBACK` axis in `compile_truth.py`. Unrated articles score a neutral `0.5`, so introducing this weight leaves the relative order of never-rated articles untouched — only rated ones move.
- **`reflect.py` → `LESSONS.md`** — a git-diffable digest bucketing articles into *Trusted* and *⚠ Contested — review or retire*. Regenerated each run; zero LLM cost.
- **`kb_health`** gains a `feedback` block listing the most-contested articles alongside the automated contradiction quarantine.

The store lives at `knowledge/retrieval-feedback.json`. Idea borrowed from [Graphify](https://github.com/Graphify-Labs/graphify)'s `save-result` / `reflect` learning overlay.

---

## Inline Rationale Nodes

Design rationale often lives *next to the code* — `// HACK: force a repaint, the iframe swallows the first frame`, `/** @deprecated use bulkAssign() */` — not in the knowledge base. The call-graph parser now promotes these to first-class graph nodes so that knowledge is queryable.

```bash
# All deprecations across the PHP codebase:
find_rationale { "tag": "DEPRECATED" }
# Every hack mentioning "iframe":
find_rationale { "tag": "HACK", "query": "iframe" }
```

- **Recognized tags** — `WHY`, `HACK`, `NOTE`, `TODO`, `FIXME`, `XXX`, `BUG`, `WARNING`, `OPTIMIZE`, `DEPRECATED` (`@deprecated` folds into `DEPRECATED`).
- **Attachment** — a comment inside a method body attaches to that method; a docblock 1–3 lines above attaches to it (covers `@deprecated`); otherwise it attaches to the containing class. File-header comments are dropped.
- **Graph shape** — each becomes a `note:<file>:<line>` node with kind `rationale` and an `annotates` edge from its owner. Notes are degree-1 leaves, so Leiden clusters them into their owner's community without adding hub noise; they also flow into `get_neighborhood` and the graph exports for free.
- **Also surfaced** in `get_file_deps` under an **Inline Rationale** heading.

Idea borrowed from [Graphify](https://github.com/Graphify-Labs/graphify)'s rationale nodes.

---

## Merge-Order Conflict Risk

With a chronically-dirty `main` and several worktrees open at once (this project's normal state), the question that bites at merge time is *which branches, merged in the wrong order, will collide?* `git` sees textual conflicts; it can't see semantic coupling.

```jsonc
// code-intel MCP — auto-detect branches ahead of main:
merge_order_risk { "base": "main" }
// or compare specific branches:
merge_order_risk { "base": "main", "branches": ["feat/billing", "feat/checkout"] }
```

- **Direct file conflicts** — the same file changed on 2+ branches. Git *will* conflict; merge those back-to-back.
- **Community-overlap risk** — different files that live in the same Leiden community (e.g. two branches reshaping the billing subsystem from different files). No textual conflict, but a coupling risk worth reviewing together — the signal plain `git` can't surface.

`scripts/merge_risk.py` holds a pure, testable core (`compute` / `render`); the MCP tool wires in `git diff` against `PROJECT_ROOT` and the cached community partition. Idea borrowed from [Graphify](https://github.com/Graphify-Labs/graphify)'s `prs --conflicts`.

---

## Live File Watcher

Run `scripts/watch.py` alongside `viewer.py` to keep the article and codebase indexes live as you edit:

```bash
uv run python scripts/watch.py
# 2026-04-26 14:32:11 watch INFO Watching /c/wamp64/www/AiTutor/knowledge
# 2026-04-26 14:32:11 watch INFO Watching /c/wamp64/www/AiTutor/src
# 2026-04-26 14:32:11 watch INFO Watcher up. Ctrl-C to stop.
```

The watcher classifies each filesystem event into `article` (markdown under `knowledge/concepts/`, `connections/` or `qa/`), `daily` (markdown under `knowledge/daily/`), or `codebase` (any supported extension under `src/`, `assets/`, `templates/`, `config/`). Events are debounced for **2 seconds** of quiet, then dispatched to `reindex_articles()`, `reindex_daily()`, or `index_codebase.reindex_single()` as appropriate. Cross-process locking (see [Cross-process Safety](#cross-process-safety)) means the watcher and a manual `ingest.py` can run simultaneously without corrupting the SQLite-backed Chroma store.

It's a foreground process — `Ctrl-C` shuts down the observer cleanly. Failure of any single reindex is logged but never crashes the watcher loop.

---

## Self-Upgrade

Inspired by [gstack](https://github.com/garrytan/gstack)'s upgrade flow. The engine ships with a periodic version check that surfaces a one-line notice at session start when a new release lands, and a dedicated skill (`/memory-compiler-upgrade`) that handles the prompt + execution.

### How it works

1. **`VERSION` file** at the repo root is the source of truth for the installed release.
2. **`scripts/check_update.py`** is invoked by the SessionStart hook. It probes `https://raw.githubusercontent.com/hzlatarski/symfony-claude-context-engine/main/VERSION` (cached for 6h, snooze-aware) and emits one of:
   - `UPGRADE_AVAILABLE <old> <new>` — remote ahead of local
   - `JUST_UPGRADED <old> <new>` — surfaced once after a successful upgrade so the agent can render "what's new" from `CHANGELOG.md`
   - silence (offline / up-to-date / snoozed / disabled)
3. **`hooks/session-start.py`** injects the notice as `## Memory Compiler Update Available` into the session context. The agent reads it and runs `/memory-compiler-upgrade`.
4. **`/memory-compiler-upgrade` skill** (installed at `~/.claude/skills/memory-compiler-upgrade/SKILL.md`) prompts via `AskUserQuestion` with four options:
   - **Yes, upgrade now** — runs `scripts/upgrade.py` (`git fetch`, `reset --hard origin/main`, `uv sync`, migrations). An install with work of its own (another branch, commits that are not on the remote, uncommitted files) is left alone: exit code 5
   - **Always keep me up to date** — sets `auto_upgrade: true` in `~/.memory-compiler/config.json`, then upgrades
   - **Not now** — snoozes with escalating backoff (24h → 48h → 1 week)
   - **Never ask again** — sets `update_check: false`; re-enable with `MEMORY_COMPILER_UPDATE_CHECK=1`
5. **After the upgrade**, the next session-start surfaces `JUST_UPGRADED` and the agent renders 5–7 bullets summarising the diff between the old and new `## [version]` blocks in `CHANGELOG.md`.

### State directory

```
~/.memory-compiler/
├── config.json            # {auto_upgrade, update_check}
├── last-update-check      # "<epoch> <latest version>" — 6h cache, shared by all projects
├── update-snoozed         # "<version> <level> <epoch>"
└── just-upgraded-from     # old version + install folder — consumed once by the skill
```

### Manual usage

```bash
# Check (bypassing cache + snooze) and prompt if anything is available
/memory-compiler-upgrade

# Direct probe — prints UPGRADE_AVAILABLE / JUST_UPGRADED / nothing
uv run python scripts/check_update.py --force

# Force a non-interactive upgrade (skips the AskUserQuestion prompt)
uv run python scripts/upgrade.py

# Also when the install has local commits or changes. They are kept on a
# backup branch and in a stash, but the release takes their place.
uv run python scripts/upgrade.py --replace-local
```

### Env overrides

| Variable | Effect |
|---|---|
| `MEMORY_COMPILER_AUTO_UPGRADE=1` | Skip the prompt and upgrade silently when an update is detected |
| `MEMORY_COMPILER_UPDATE_CHECK=0` | Disable update checks entirely (the SessionStart probe stays silent) |
| `MEMORY_COMPILER_REMOTE_VERSION_URL` | Alternate raw `VERSION` URL for testing or self-hosted forks |
| `MEMORY_COMPILER_STATE_DIR` | Alternate state dir (defaults to `~/.memory-compiler/`) |

### Migrations

Place per-version migration scripts under `scripts/migrations/v<X>.<Y>.<Z>.{sh,py}`. The upgrader runs every script whose version is strictly greater than the old `VERSION` and ≤ the new one, in semver order. Scripts must be idempotent. A dependency or migration failure aborts the upgrade, returns non-zero, and does not write the success marker. The version the upgrade came from stays noted in `.cache/upgrading-from`, so running `upgrade.py` again repeats what is still owed.

An upgrade does not touch `.claude/settings.json` or `~/.claude.json`. When a release changes how hooks or servers are started, its changelog says to run `python install.py --config-only`.

---

## Cross-process Safety

Concurrent writers — the watcher, a `SessionEnd` flush, a manual `ingest.py`, a `reindex.py --all` — coordinate via per-collection file locks under `knowledge/chroma/active/.locks/`. Compilation has a separate whole-process lock, and each session flush holds a per-session transaction lock from cursor check through cursor advancement. `state.json` changes use a locked read-modify-fsync-atomic-replace operation, so independent writers do not overwrite one another.

The default acquisition timeout is 60s (`CHROMA_LOCK_TIMEOUT_SECONDS` in `scripts/config.py`). If a process crashes mid-write, the OS releases the lock file handle and the next acquirer reclaims it automatically — no manual cleanup required.

---

## Technical Reference

- **[AGENTS.md](AGENTS.md)** — article schema, hook architecture, script internals, source handler API
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — retrieval pipeline, four-store data model, MCP routing

## Credits

- Forked from [coleam00/claude-memory-compiler](https://github.com/coleam00/claude-memory-compiler) by Cole Medin
- Inspired by [Andrej Karpathy's LLM Wiki pattern](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- Verbatim drawer layer concept from [MemPalace](https://github.com/MemPalace/mempalace)
- Retrieval-outcome feedback loop, inline rationale nodes, and merge-order conflict risk adapted from [Graphify](https://github.com/Graphify-Labs/graphify)
- Built on the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk) and [FastMCP](https://github.com/modelcontextprotocol/python-sdk)

## License

MIT
