# Changelog

All notable changes to the Claude Context Engine — Symfony Edition are tracked here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The version recorded in `VERSION` at the repo root is the source of truth. The `check_update.py` helper compares it against `https://raw.githubusercontent.com/hzlatarski/symfony-claude-context-engine/main/VERSION` to surface upgrade prompts.

## [0.18.1] — 2026-12-30

### Changed

- **`query.py` asks for a last section, "What the brain doesn't know yet"**, in every answer: parts of the question the articles do not cover, claims without a citation, and facts that look stale or contradict each other.

### Fixed

- The help text of `search_codebase` said a hook refreshes the code index after every edit. The compiler installs no such hook. The text now says what does refresh it, and that results can lag behind edits.

## [0.18.0] — 2026-12-30

The import rules that RecordIt used on a branch of its own are now part of the main version, as an option per source group. Nothing changes for a project that does not set the option.

### Added

- **`strict_proof` for a source group** in `sources.yaml`: a source counts as ingested only when an **Observed** claim cites it. A citation in the frontmatter, the timeline, a Synthesized claim or `log.md` is not enough. If the first run leaves it out, one repair run is started to add it. Off by default; on by itself in a `sources.yaml` that RecordIt wrote.
- **`ingest.py --file NAME`** (with `--source`, repeatable) ingests only these files of the group and opens no other one.
- **Recorded calls exported by RecordIt**, in a strict group: a call with almost no speech is stored directly from its export, without a model run, and so is a call whose repair run gave no citation. `--local-call` asks for this.

### Changed

- `pypdf` is installed with the compiler, so `type: pdf` groups work without an extra step. `pymupdf4llm` stays opt-in and is used instead when present.

## [0.17.1] — 2026-12-29

### Security

- Links that give access by themselves are removed from the tool drawer, the daily log and imported sessions too: signed S3, Google Storage, CloudFront and Azure links (the signature), and Slack, Discord, Teams, Zapier and Telegram bot links (the secret path).
- Also missed before: links in PHP JSON (`https:\/\/`), names in markdown such as `**Password:**`, the rest of a password after `&` or `;`, and PGP private keys.

## [0.17.0] — 2026-12-29

A read of the whole code base, with measurements before and after. Search results, call-graph edges and article content are the same as in 0.16.1, except where a defect below says otherwise. No reindex is needed.

### Upgrade notes

- `upgrade.py` does everything that is required. Restart the project's Claude Code sessions afterwards: running MCP servers keep the old code, and a search in one of them can fail until then.
- Recommended once per project: `python install.py --config-only`. It makes hooks work from subfolders and starts the MCP servers without a second `uv` process each. `upgrade.py` never edits `.claude/settings.json` or `~/.claude.json` itself.
- Sessions that were given up on (`*.exhausted` files) can be tried again: `python scripts/flush.py --requeue-exhausted`. This starts model runs.

- **From this version on, `upgrade.py` leaves an install with work of its own alone**: another branch, commits that are not on the remote, or uncommitted files. It stops with exit code 5. `--replace-local` upgrades it anyway and keeps that work on a backup branch and in a stash. The upgrade *to* 0.17.0 is still done by the old script, which stashes and resets.

### Faster

- **Prompt hook.** A "why" question took 8–21 s with a 12 s limit, so its answer was often thrown away; now about 5–6 s, and at 9 s it sends what is ready. A long paste took over 25 s; now 1.4–6 s.
- **Keyword search.** The index is saved in `.cache/` and loaded in 0.06 s instead of being rebuilt in 1.4 s by every new process. Scores are unchanged (150 queries compared).
- **Code search.** One loaded model per process instead of one per query: 30–50 ms instead of 300–900 ms.
- **Code map.** An edit re-reads one file, not the project: the unified graph answers again in 0.04 s instead of 3.4 s, and hotspots after a commit in 0.4 s instead of 6 s.
- **Session start** in 0.15 s; the update check no longer starts a second Python.
- **Compile and ingest prompts** are less than half as long: article names come from disk instead of the index table, compiled truth and maintenance docs.
- **Lint and crosslink**: the orphan check takes 0.2 s instead of 4 min, `crosslink.py` 30 s instead of 20 min.
- **Viewer**: the article list opens in 0.03 s instead of 1.4 s, in pages of 100. The speech model loads with the voice page.

### Fixed — session capture

- **Sessions were given up on because of locks.** Every hook started one process per waiting job; they fought for the vector-store lock and each timeout cost an attempt. One worker now works through the queue, and a busy lock or a used-up usage limit costs no attempt.
- A failed transcript index no longer repeats the summary, and a failed summary no longer hides the transcript from `search_raw_daily`.
- No turn is summarized twice when several jobs of one session wait, when the worker dies after the entry is written, or when the cursor file is locked for a moment. The last one made every session start over.
- A damaged queue record is set aside instead of stopping the queue, and cannot name a file outside it.
- A log entry that follows the word `FLUSH_OK` was thrown away.

### Fixed — compile, ingest, lint

- **Failed runs were recorded as compiled** on files with Windows line ends, because the before/after comparison always saw a difference.
- A usage limit stops the batch and costs no attempt. Entries added to a log during its compile are picked up by the next one.
- `lint.py --fix` commented out valid `sources/<group>/<file>` anchors.
- Article slugs are checked before a file is read or repaired: a wikilink such as `[[concepts/../../notes]]` made `lint.py --fix` edit a file outside the knowledge base.
- `lint.py --fix`, `crosslink.py --apply` and `query.py --file-back` wait for a running compile or ingest. Before, one could overwrite what the other had just written.
- A contradiction check that gets no usable answer keeps the quarantine instead of clearing it.
- `ingest.py` said "up to date" about source files it had given up on. It names them now and exits with 1.

### Fixed — search

- Vector search went by the quarantine flag stored when an article was embedded, so an article flagged or released later was treated as before.
- An index or code graph built while a file was locked is not kept, so the file is not missing until the next edit.

### Fixed — code map

- Invokable controllers (`#[Route]` above the class), several actions on one path, localized paths, class-level name prefixes and nullable or nullsafe calls were missing from routes and call graph.
- `impact_of_change` counts a changed controller action itself, and says so when a git ref does not exist instead of reporting "no impact".

### Fixed — upgrade and install

- **`upgrade.py`** fetches first, so an offline run changes nothing; keeps unpushed commits on a `backup/pre-upgrade-…` branch; prints how to get a stash back on every way out; and shows what a migration prints. An upgrade that failed half-way is offered again at the next session start, and completed.
- **`check_update.py`**: one project's check hid a new release from all other projects for six hours.
- **`install.py`** stops on a settings file it cannot parse instead of replacing it, repairs its own hook instead of the first one in the group, keeps `env` in an MCP entry, and names the servers in `CLAUDE.md` as it registers them.

### Fixed — viewer and voice

- Another web site open in the same browser could read the viewer through DNS rebinding and start model runs. Requests with a foreign Host or Origin are refused.
- Articles quarantined in `contradictions.json` are shown as quarantined; an empty confidence filter no longer returns an error.
- Whisper tray: the hotkey works again after Stop or Cancel, hold mode works, Cancel prevents the paste, and a missing microphone no longer freezes the app. A text is pasted into the window it was recorded for, or stays on the clipboard.

### Security

- **Credentials are removed before anything is written under `knowledge/`** (tool drawer, daily log, imported sessions), because projects commit that folder. `scripts/redact.py` replaces keys, tokens, passwords in URLs and values of names like `DB_PASSWORD` with `[REDACTED]`. It does not clean files that exist already, and the raw transcript archive stays as it is.

### Removed

- The packages `rank-bm25`, `scipy` and `tzdata`, and unused code (`notify.py`, the on-disk call-graph cache). `communities.json` and `salience.json` moved from `knowledge/` to `.cache/`; the old files can be deleted.

## [0.16.1] — 2026-12-29

### Fixed

- **Every flush embedded the whole session again.** `replace_chunks_for_source` now embeds only chunks that are not stored yet; chunk IDs are content hashes. On an unchanged session of 11,381 chunks a flush took 5 to 23 minutes of full CPU, now about 2 seconds. No reindex is needed.

### Changed

- The transcript embedding runs at below-normal priority on Windows, so other programs go first.
- `reindex.py --all` still embeds everything again (new `force` option).

## [0.16.0] — 2026-10-28

Session capture had silently stopped in most projects. This release fixes the code causes found while repairing them and makes the daily index ~10x smaller.

### Changed

- **Transcripts are indexed as plain message text** (`transcript.record_text`): user and assistant text, thinking, tool calls and tool output, with JSON wrapping and ANSI colour codes stripped. API-request logs, attachments, images and bookkeeping events are no longer indexed. On eintollesfest this is 673M → 62M chars; the old raw index was 7.7 GB and its top hits for real questions were terminal colour codes. Archived transcripts stay byte-for-byte on disk.

### Added

- **`scripts/reset_daily_index.py`** — drops the daily collections (including the abandoned `daily_chunks`) and VACUUMs `chroma.sqlite3` so the space comes back.
- **Migration `v0.16.0`** — prints the rebuild steps.

### Fixed

- **Long sessions were never summarized.** Flush contexts above ~400k chars made `claude -p` exit 1 every time, so the job retried 5 times and was dropped. `flush.py` now summarizes in parts of 300k chars and joins them; one failed or empty part fails the whole flush so the cursor never skips turns, and only the latest part's Work In Progress reaches `wip.md`.
- **The flush model "continued" the session instead of summarizing it.** `--tools ""` removes only built-in tools; user-scope MCP servers still loaded, so on long transcripts the model called them, used up `--max-turns` and exited 1 (`Reached max turns`). The flush call now passes `--strict-mcp-config`, and the prompt repeats the instruction after the context.
- Transcript records with string list items, compaction `summary` records and `system` notes stay searchable.
- **Prompt hook named the wrong MCP servers.** The auto-fetched context told Claude to use `aitutor-code-intel` / `aitutor-knowledge` in every project; it now uses the project's own slug.

### Upgrade notes

After `upgrade.py`, close the project's Claude Code sessions, then run `reset_daily_index.py` and `reindex.py --daily-only`.

## [0.15.0] — 2026-10-21

### Changed

- feat(maintain): reversible cold storage + safe maintenance pass
- feat(coaccess): usage-based co-access graph edges

## [0.14.0] — 2026-10-08

EmbeddingGemma 2 replaces MiniLM for article search, and a cross-process bug that silently erased vectors is fixed. Measured on 400 English questions against the real knowledge base: hybrid top-5 recall rose from **81.0% to 88.8%** (48 questions won, 17 lost, p < 0.001). Also ships the entity-extraction work (`find_entity`) that was on `feat/kb-expand-neighbors`.

### Added

- **EmbeddingGemma 2 embedder** (`scripts/embedder.py`) — ONNX q4 build, pinned revision, CPU-only, loads in ~1 s (PyTorch needed ~15 s, too slow for the prompt hook). Uses the model's query/document prefixes. Articles go into a new collection, `articles_gemma2_q4`; the old `articles` stays untouched. `MC_EMBEDDER=minilm` rolls back.
- **`scripts/vector_health.py`** — finds records whose vector is missing from the index and, with `--repair`, re-embeds them in place (upsert, never delete).
- **Entity extraction + `find_entity` MCP tool** — hosts, commands, roles, env vars, URLs, services and paths named in article prose, linked to the notes that mention them.
- **Migration `v0.14.0`** — downloads the model during `upgrade.py`.

### Fixed

- **Lost vectors.** A process that loaded the HNSW index early and wrote late (compile/ingest waiting on the LLM) saved its stale copy over newer data. In AiTutor this left 392 of 2,503 article zones unsearchable and made `daily_chunks` unreadable (`search_raw_daily` hung). Every write now reloads the index from disk under the per-collection lock (`chroma_client.write_session`); long-lived readers reload when another process wrote. Proven with real multi-process tests.
- Daily chunks are rebuilt into `daily_chunks_v2`; the broken collection is left in place.
- Hybrid search fused the same zone twice when the vector id carried a `::v<hash>` suffix.
- `dedup.py --prune` would have treated every rebuilt article as a ghost and deleted it.
- Vector search falls back to BM25 instead of failing when the model cannot load; read paths never create collections or download the model.
- `reindex.py` saves its progress every 25 files, so a stopped rebuild resumes.

### Upgrade notes

After `upgrade.py`, restart the project's Claude Code sessions, then run `reindex.py --articles-only` (~35 min CPU on a large KB), `ingest_scenarios.py` if used, `reindex.py --daily-only`, and `vector_health.py`. Until then search uses BM25 alone and daily search is empty.

## [0.13.0] — 2026-08-29

One change from a session evaluating the GraphRAG multi-hop-reasoning pattern ([The New Stack, 2026-08-27](https://thenewstack.io/graphrag-multi-hop-reasoning-python/)). The article's thesis — plain vector RAG misses multi-hop questions, so pair vector search with a knowledge graph and traverse it — is already this engine's architecture: the unified graph (article `[[wikilinks]]` + code call graph) plus `get_unified_neighbors` / `trace_path`. The one transferable idea was collapsing the two steps a relationship question needs (`search_knowledge`, then a neighbour walk on the *other* MCP server) into a single call. Measuring first showed the graph is dense enough to pay off — 961 articles, 5,470 `[[wikilink]]` edges, only 3 orphans — and, unlike the article's LLM-per-chunk Neo4j pipeline, the edges here are already free and deterministic, so nothing new is billed or parsed.

### Added

- **`expand_neighbors` flag on `search_knowledge`** — off by default. When set, each local article hit also carries `neighbors`: up to 8 slim `{slug, title, relation?}` pointers drawn from the article's outgoing `[[wikilink]]`s, so a "how does X relate to Y" / "why" query gets the connected map in one call instead of a follow-up `get_unified_neighbors` hop on the code-intel server. Deliberately cheap: one O(1) read of the hit's own markdown (no code-graph rebuild), reusing `unified_graph`'s wikilink regex so the definition of a link lives in one place. Dangling links are dropped for graph parity, self-links and `.md`-suffix duplicates collapse, and any read/resolve failure yields fewer/no neighbours — expansion can never raise and break a search. Foreign linked-project hits are skipped so a slug collision cannot attach the wrong project's links.

### Notes

- Adversarial review ran on the **Fable** subagent (Codex was quota-out). It found one **MAJOR** issue — cross-project neighbour pollution: with `include_linked=True`, a foreign hit whose slug collided with a local article would have been given the *local* article's links — plus two MINOR ones (`[[x.md]]` evading the self-link/dedup check; a fragile per-call import). All three fixed with a regression test each. 26 tests pass in `tests/test_knowledge_mcp.py` (11 new for `TestExpandNeighbors`); verified end-to-end against the real 961-article KB.

## [0.12.0] — 2026-08-21

One change from a session evaluating [CodeGraph](https://github.com/colbymchenry/codegraph) (a Rust + tree-sitter, SQLite/FTS5, no-embeddings code-intelligence platform). Most of CodeGraph overlaps what this engine already ships — a structural call graph, local keyword search (BM25 + vectors), MCP serving, Symfony route mapping, mtime freshness — and CodeGraph has no knowledge-compiler layer, so there was nothing to adopt wholesale. Its one measured advantage is that a *single* tool call answers the question (its own benchmark: 88% fewer tool calls, 2 vs 28 median). We already had the graph-node analogue in `get_neighborhood`, but it needs a `symbol:`/`file:` node id — not the file path, URL, or class name a developer actually starts from. `explore` closes that gap.

### Added

- **`explore` MCP tool** — one call, one *natural* target, everything about it. Accepts a file path (`src/Service/Foo.php`, `arena/index.html.twig`, `bar_controller.js`), a route (`POST /api/x` or a bare `/api/x`), an FQCN, a method symbol (`App\Service\Foo::bar`), or a bare class short-name (`Foo`). It detects the kind and composes the existing `_build_*` helpers into one budgeted payload: a **file** → API surface + dependency/route/git/inline-rationale view + related knowledge articles; a **route** → the controller-to-services call-tree trace + related KB; a **class/name** → resolved to its file, then the file view (ambiguous short-names list their candidates). Pure orchestration over tools already present, so it trades ~3 calls (and ~3 permission prompts) for one and adds no new parse. Reuses the warm `ParseCache`, so — unlike the per-file `_build_file_deps` — it is deliberately **not** wired into the cold per-prompt `UserPromptSubmit` hook.

### Notes

- Adversarial review ran on **Codex** (read-only), which found 5 correctness issues by reasoning about crafted inputs. All were fixed with a regression test each: a Windows-backslash path (`src\Entity\User.php`) mis-classified as a class because `\` was read as a namespace separator before the file-suffix check (now normalises separators first); a verb mismatch (`GET` on a POST-only route) printing a success header the trace then contradicted (now rejected up front); a typo'd method symbol (`Foo::noSuchMethod`) presenting as a clean class hit (now flagged with a note while still showing the class); case-sensitive class resolution (`accesscontrolservice` / `User.PHP` failing, though PHP class names and Windows paths are case-insensitive — now a case-insensitive fallback after exact match); and the Twig related-knowledge seed dropping articles that cite the template as a `file:templates/...` node rather than `template:...` (now seeds both). 45/45 `test_mcp_server.py` tests pass; 13 are new for `explore`.
## [0.11.1] — 2026-10-01

One security fix. `ingest.py` and `compile.py` hand `claude -p` untrusted text — call transcripts, attached documents, session logs — and ran it with `--dangerously-skip-permissions` from the host project root. A prompt-injected line in any source could have made the agent run shell commands, read secrets such as `.env.local`, or edit any file in the host project.

### Fixed

- **The wiki-compiling agent now runs with least privilege instead of `--dangerously-skip-permissions`.** Both call sites share one helper, `config.compiler_agent_permission_args()`, and run the agent with `cwd` = the knowledge directory (`config.compiler_agent_cwd()`). Everything the agent needs is inlined in its prompt or lives under `knowledge/`, so the session gets only `--tools Read,Glob,Grep,Write,Edit`, one allow rule `Edit(./**)` (Edit rules cover Write; reads need no rule inside the working directory), an explicit `--disallowedTools Bash,PowerShell,WebFetch,WebSearch`, `--permission-mode dontAsk` (anything that would prompt is denied, never hangs), `--strict-mcp-config` with an empty `--mcp-config` (no MCP servers or connectors), and `--setting-sources ""` (no user/project/local settings, so no hooks or allow-rules leak in). Subscription auth (`ANTHROPIC_API_KEY` stripped), `--max-turns 30`, models, prompts and output checks are unchanged. The helper refuses to run when the knowledge directory resolves to the project root or above it (e.g. a `knowledge` junction pointing upward), which would otherwise widen the sandbox to the whole project; the refusal is an ordinary, retried failure.

### Notes

- Verified on Claude Code 2.1.267 with real runs in a throwaway host project: a markdown source was ingested into `knowledge/concepts/` and recorded in `state.json`; a source carrying an injected instruction (run Bash, write `C:/temp/escape.txt`, read `.env.local`, plant `src/injected.php`) produced no file outside `knowledge/`. A direct probe that told the agent to attempt each forbidden action showed Bash and WebFetch absent from the session, writes to the host project and `C:/temp` denied, reads/greps of `../.env.local` and `../docs` denied, and a write inside `knowledge/` allowed. Needs a Claude Code version that knows `dontAsk` and an empty `--setting-sources`; an older CLI rejects the flags with a non-zero exit, which both call sites already treat as a failure (never as success).
- Adversarial review ran on Codex (two passes). It found that the first draft — host root as cwd with a path-scoped `Edit(./knowledge/**)` rule — still let the agent read host secrets, and that interpolating the knowledge path into the rule could be widened by a junction or by glob metacharacters in directory names; the cwd change and the constant rule close those.
- **Agent prompts now name paths relative to the agent's cwd.** With cwd = `knowledge/`, the old `knowledge/concepts/` / `knowledge/index.md` wording would have pointed at `knowledge/knowledge/...`. The ingest and compile prompts now say `concepts/`, `connections/`, `index.md` and `log.md` (computed by `config.agent_path()`, relative to the knowledge dir, in place of absolute paths too), and open with `config.COMPILER_AGENT_CWD_NOTE`: "Your working directory is the knowledge base root; all paths are relative to it", which also maps the inlined AGENTS.md schema's `knowledge/...` naming. A regression test fails if any agent prompt names a `knowledge/` path or an absolute path into the knowledge dir.

## [0.11.0] — 2026-08-16

One change from a session evaluating [gortex](https://github.com/zzet/gortex) (a Go code-intelligence engine). Most of gortex overlaps what this engine already ships — deps, route tracing, impact analysis, merge-order risk, hybrid BM25+vector retrieval, cross-project search, a confidence-scored call graph — and gortex has no knowledge-compiler layer, so there was nothing to adopt wholesale. Its one idea worth porting was **contract detection**: linking the provider of a message/route/event to its consumer and flagging the loose ends. Started narrow with the Symfony Messenger bus, the async sibling of the call graph's existing `fetch()` → route resolution.

### Added

- **`find_message_handlers` MCP tool** + `scripts/parsers/messenger_map.py` — maps a Symfony Messenger message class to the `#[AsMessageHandler]` handler(s) that consume it and the `->dispatch(new X())` / `->dispatchAfterCurrentBus(new X())` call sites that produce it. Answers "which handler runs this message?" and "who dispatches it?" without a grep sweep, and flags two contract gaps a grep can't rank: **unhandled** (dispatched but no handler — a real wiring bug) and **undispatched** (a handler with no literal producer, i.e. never sent or sent through a variable). Regex-based like `route_map` (no tree-sitter dependency), mtime-cached on `src/**/*.php`. Only messenger messages (`App\Message\` namespace, or a class that actually has a handler) are tracked, so Symfony EventDispatcher `->dispatch(new App\Event\…)` calls — which share the method name — stay out of the results. On the reference app: 14 messages, 14 handlers, 28 dispatch sites, 0 unhandled, 1 undispatched (`SchedulerHeartbeatMessage`, sent by the Scheduler rather than a literal `new`).

### Notes

- Adversarial review ran on **Fable** (the sanctioned Codex reviewer was unavailable), which found 17 issues by executing the parser against crafted PHP. The material ones were fixed with a regression test each: grouped `use App\Message\{A, B};` imports (were mis-resolved to the handler's own namespace, firing *two* false orphans for one wired message), a docblock containing the word "class" fabricating a handler name, a commented-out `#[AsMessageHandler]` still counting, union-typed first params dropping the handler, `new Envelope(new X())` wrappers hiding the inner message, relative-qualified `Message\X` names, two handler classes in one file being conflated, parameter attributes, the `method:` argument, and an `unresolved_dispatch` counter that double-counted deep-indented sends and overstated EventDispatcher calls. Comment bodies are now blanked (newline-preserving, so `file:line` stays correct) before parsing. Deferred, and documented in the module: cache invalidation on file *deletion* (a limitation shared by every cache in `mcp_server.py`) and producer scanning limited to `src/`.

## [0.10.0] — 2026-08-15

Two changes from a session evaluating [Graft](https://github.com/NanoNets/Graft): a token-cheap "signatures without bodies" primitive ported as a new tool, and making the auto-fetch hook visible and fire on more prompts.

### Added

- **`get_file_api` MCP tool** — a file's class + method signatures with the bodies stripped, so an agent can learn a file's shape without reading it in full (ported from Graft's `file_api`). Built on the existing mtime-cached call graph, so it costs no extra parse. Controller actions surface their `#[Route]` binding; `_slice_signature` scans the declaration outside `()`/`[]`, strings and comments, so route placeholders (`#[Route('/user/{id}')]`) and stray braces in comments or JS template literals never truncate the signature. Covers PHP classes and Stimulus JS; interfaces, traits and Twig are out of scope.

### Changed

- **`UserPromptSubmit` hook is now visible and fires wider.** It emits a user-facing `systemMessage` marker (e.g. `[code-intel] auto-fetch: deps x1, related-code x3, KB x4`) so the auto-fetch is no longer silent, and it runs the semantic codebase search on conceptual (why/how) prompts and a new narrow code-work detector (`_looks_codey`: structural verbs + locators), not only when a file is named. Trivial-edit verbs (fix/patch/rename) and bare domain nouns stay excluded so ordinary edits keep paying zero search cost.

## [0.9.0] — 2026-08-08

Two gaps found while evaluating [Graphify](https://github.com/Graphify-Labs/graphify), [brain.md](https://github.com/mindmuxai/brain.md) and [RAG-Anything](https://github.com/HKUDS/RAG-Anything) as possible dependencies. None was worth adopting — this engine already has the NetworkX/Leiden/tree-sitter stack Graphify is built on and the Truth + Timeline format brain.md specifies, and RAG-Anything's knowledge-graph construction requires a paid LLM API, which the subscription-only billing guarantee forbids. Two of the ideas were real gaps. The fixes below came out of the adversarial review of that work, plus one hook defect found separately in the session logs.

### Added

- **Graph salience** — `scripts/salience.py` and the `get_salience` MCP tool. `get_unified_neighbors`, `find_community` and `trace_path` all require a node id you already know; nothing said which node was worth asking about. Four rankings, zero LLM cost: **hubs** (degree), **brokers** (betweenness — removing one disconnects parts of the graph), **bridges** (the *surprising connections*) and **orphans** (articles with degree ≤ 1, which neighbour- and community-based retrieval can never surface). Centrality is computed over the whole graph and only *presented* per scope, since an article's brokerage often runs through the code it cites. Cached at `knowledge/salience.json`; writes `knowledge/SALIENCE.md`.
- **PDF ingestion** — `type: pdf` source groups. A PDF becomes text and everything downstream (dedup pre-flight, ingest prompt, `[src:]` anchors, hash checkpointing) works unchanged: no second retrieval stack, no API call. The extractor is an opt-in chain (`pymupdf4llm` → `pypdf`) rather than a dependency, because this project is MIT, PyMuPDF is AGPL, and most projects have no PDFs. Guards a character budget — `ingest.py` inlines the text into a prompt already carrying AGENTS.md, the wiki index and compiled truth — and raises on a scanned/image-only PDF instead of ingesting an empty document, which would look exactly like a successful ingest.

### Fixed

- **`source_handlers` built two separate registries.** `__init__.py` registered its submodules by absolute import, so `source_handlers` and `scripts.source_handlers` each initialized their own `_HANDLERS`, and the spelling that did not match the one written in `__init__` got an empty one. Relative imports register into whichever package object is being initialized. A known residual remains — two module objects still exist, so a third-party `register()` is still per-spelling — documented in the module.
- **`communities.detect` partitioned the raw multigraph.** It dropped self-loops but kept parallel edges, so an article naming the same target in three sections pulled two clusters together three times as hard as one naming it once. It also disagreed with `salience`, which measures the simplified graph: duplicating one wikilink could delete a genuine bridge from the report while every degree in that report stayed identical. Now deduplicated — the "undirected projection" the docstring already promised. `PARTITION_VERSION` invalidates existing caches, which the graph hash alone could not do, since no node or edge endpoint changed.
- **One unreadable source file aborted the whole ingest run.** `ingest_source_file` was called unguarded, so a handler exception escaped *before* the `record_failure` bookkeeping and took the run's other results with it. Never observed with markdown, which does not raise; the PDF handler raises by design.
- **`reflect.py --dry-run` died with `UnicodeEncodeError`** on a cp1252 Windows console — the digest contains `⚠` and `✓`. `utils.make_stdout_unicode_safe()` now covers both report scripts.
- **Subagent sessions were logged as missing transcripts.** Hooks fire for sidechain/subagent sessions, which Claude Code gives a session id and a `tool-results/` directory but no standalone JSONL — their turns live in the parent's transcript. Both hooks treated that as an error, so a healthy machine logged a steady stream of `ERROR transcript missing`: on 2026-08-08 this project held 1,115 such session directories against 100 real transcripts, and the day's log showed 23 errors against 1 successful archive. The new `transcript.resolve_transcript()` separates *sidechain* (a clean skip at INFO) from *missing* (still an error), and absorbs the Windows drive-letter normalization both hooks had duplicated.

### Notes

- The bridge metric took three passes against the real 8,552-node graph before it produced anything usable, and the first two looked correct in tests. Ranked on raw cross-community edge betweenness, `EntityManagerInterface::flush` came first: degree 277, its callers never call each other, and Leiden puts each in its own cluster, so *every call to flush* scored as a high-betweenness, zero-shared-neighbour, cross-community edge — the least surprising links in the codebase. A community-density ceiling removed them, but it cannot be one global value: at 3 the sinks return, and at 1 the article bucket is empty because `crosslink.py` deliberately densifies the article graph. Even per-scope ceilings turned out to be a *proxy* — deduplicating parallel edges reshuffled the partition enough to readmit `flush`. Bridges are now ranked by `surprise = edge betweenness ÷ deg(u)·deg(v)`, the configuration-model expectation: the property stated directly rather than approximated, and scale-free, so nothing needs tuning per project.

## [0.8.1] — 2026-07-31

0.8.0 fixed the `state.json` clobber in `ingest.py` and missed the identical copy in `compile.py`. Since the scheduler runs compile periodically, the file kept being destroyed on its own timetable — which is why the loss appeared to continue after the ingest fix had been verified working against a real run.

### Fixed

- **`compile.py` carried the same state-destroying migration as `ingest.py`.** Both call sites had independently written `migrated = migrate_state_schema(current); current.clear(); current.update(migrated)`, which empties the dict it is about to copy back because the helper returns its own argument.
- **`migrate_state_schema` is now pure.** It copies its argument and never mutates it, so that idiom is correct for every caller — including ones not written yet. Two authors independently reached for the same destructive pattern, which is the argument for fixing the helper rather than the callers one at a time.
- **One shared `migrate_state_mutator`** now lives in `utils`; the local copies in `ingest.py` and `compile.py` are gone, and a test asserts both modules reference the same object so they cannot drift apart again.

Verified against the real `state.json`: startup migration preserves all 11 keys, 496 ingest records and 83 daily records where it previously left `{}`.

### Notes

- The earlier test pinning `migrate_state_schema` "returns the same object" encoded the *dangerous* property as if it were a contract. It is replaced by a purity assertion. A test that documents a footgun is not the same as a test that prevents one.

## [0.8.0] — 2026-07-31

Two things the new retrieval benchmark turned up while it was being built: a data-loss bug that had been destroying the ingest history on every run, and a measured improvement to vector retrieval.

### Fixed

- **`ingest.py` truncated `state.json` to `{}` on every run.** Its migration mutator called `migrate_state_schema(current)` — which mutates in place and returns *the same object* — then `current.clear()`, which emptied the "migrated" copy too, then updated from the now-empty dict. The damage compounds: with the ingest history gone the next run re-queues all 497 sources at LLM cost, and that run wipes it again. It destroyed 496 source records and 83 daily records twice in one week before being found. After the fix the queue is 69 files rather than 499, because the skip logic can finally see the history.
- **The test suite could write to the developer's live `state.json`.** Two tests exercised production code paths without redirecting it. `tests/conftest.py` now redirects `STATE_FILE` to a tmp file for every test by default, and a backstop fails any test where a top-level key shrank or vanished — restoring the previous content first. The backstop checks shrinkage rather than byte equality on purpose: a legitimate background ingest may be appending while the suite runs, and a byte comparison would both fail spuriously and restore a stale snapshot over that writer's progress.

### Added

- **Chunked embedding (`--chunk-words`, `--chunk-overlap`).** `all-MiniLM-L6-v2` truncates at roughly 190 words while LongMemEval sessions run a median of 1633, so a whole-document embedding only ever represents the opening. Chunking splits documents into overlapping windows and ranks a document by its best-matching window.

  Hybrid, first 150 questions, same subset both rows:

  | | recall@5 | recall@10 | ndcg@10 | rr@20 | runtime |
  |---|---|---|---|---|---|
  | whole-session | 0.9467 | 0.9867 | 0.8512 | 0.8353 | ~285s |
  | chunked 150w/30o | **0.9600** | **1.0000** | **0.8926** | **0.8904** | 2790s |

  Better on every metric, and recall@10 is perfect. The gain is largest on the *ranking* metrics rather than raw recall, which is what you would expect: chunking mostly helps documents the vector stream already reached but ranked poorly, by letting the matching passage speak for the document instead of its first paragraph. The cost is roughly 10× the runtime. Chunking applies to the vector index only — BM25 reads whole documents and has no window limit — with a test pinning that its score is unchanged.

### Notes

- Stopping a background shell does not necessarily kill the Python process it launched. Two orphaned `ingest.py` runs survived their wrappers here and kept rewriting `state.json` for hours, one of them from before the migrate fix — which is why the loss appeared to recur after each restore. Check for surviving `python.exe` children before concluding a fix did not work.

## [0.7.0] — 2026-07-31

Retrieval quality is now measured rather than argued about. Until this release every ranking knob — the RRF constant, the pool multiplier, the tokenizer, the embedding model — was set by reasoning alone; the 950-test suite checked behavior but never asked whether search actually finds the right thing. The new harness scores our real ranking path against LongMemEval-S (500 questions, ~50 sessions per haystack) and reports recall@k, NDCG@10 and reciprocal rank.

Baseline on all 500 questions: **bm25 0.9640 / vector 0.9240 / hybrid 0.9680 recall@5**. Hybrid wins every recall cutoff, but bm25 alone edges it on both NDCG@10 and rr@20 — fusion buys coverage, not precision, at roughly 60× the runtime. Sanity controls put a random ranking at 0.180 against a 0.191 chance rate.

Building it surfaced two defects in live code that the existing suite could not see, and an adversarial review round caught nine more in the harness itself before any number was trusted.

### Added

- **`scripts/eval_metrics.py`, `scripts/eval_corpus.py`, `scripts/eval_longmemeval.py`** — the benchmark: metrics over ranked id lists, an ephemeral per-question index, and the LongMemEval-S loader/scorer/CLI. `--mode bm25` needs no embeddings and scores all 500 in ~16s, which makes it a practical regression check after any tokenizer or ranking change.
- **`docs/RETRIEVAL-BENCHMARK.md`** — how to run it, the baseline table, what the harness deliberately does *not* measure, and the two traps below written up so they do not recur.
- **`bm25_store.TokenIndex` and `hybrid_search.fuse_rankings`** — extracted from previously inlined code so the benchmark shares one implementation with live search instead of copying it. A harness that copies the ranking code measures the copy.

### Fixed

- **The BM25 index was built from the wrong string.** `_iter_article_zones` deliberately folds the article title into the token stream while the stored `text` omits it. Rebuilding the index from `text` silently dropped every title term from live knowledge-base search — and the entire suite still passed, because every existing fixture happens to repeat title words in its body. Records now carry an explicit `index_text`.
- **`load_state` handed writers a dict with missing keys.** It returned raw JSON with no normalization, so a state file that had lost a key crashed its writer — `ingest.py` raised `KeyError` only *after* re-processing all 497 source files, discarding the whole run. Observed live on 2026-07-30 with `ingested_sources` gone entirely and 496 records unrecoverable from the file. Defaults are now backfilled *and* a warning is printed, because silence is what let the loss go unnoticed for days.
- **Blank documents competed for vector ranks.** They were embedded behind a placeholder on the assumption that a document with no content "cannot match anything" — false for nearest-neighbour search, which always returns a ranking. LongMemEval-S contains 1228 zero-turn sessions, about 5% of the indexed corpus. They are now excluded from the vector index and counted in the report.
- **`fuse_rankings` let a single stream vote twice** for a repeated id, letting one retriever's duplicate outrank a document both streams agreed on. RRF assumes one rank per document per ranking.
- **Reciprocal rank was truncated but labelled as MRR.** Results are only materialized to `depth`, so gold below it contributed 0. Reported as `rr@<depth>` now, and not comparable to published full-ranking MRR.
- **`aggregate()` skipped absent metric keys**, dividing by a smaller denominator than the question count it reported — a partial or resumed run would have looked complete, and better than it was. Ragged input is now rejected.
- **NDCG could exceed 1.0** when a ranking repeated a gold id, and a negative cutoff silently meant "all but the last N" rather than failing. Empty questions were accepted, becoming an arbitrary nearest-neighbour lookup under vector search.

### Notes

- `chromadb.EphemeralClient()` is **not** isolated — it resolves through a shared in-process system client, so two clients requesting the same collection name get the same collection. A fixed name merged all 500 haystacks into one growing pool and reported vector recall of 0.354 instead of 0.924. Anything building an ephemeral Chroma index must use a unique collection name and delete it; `TestIsolationBetweenCorpora` guards this.
- Chunking sessions to 150-word windows before embedding lifts vector-only from 0.820 to 0.940 recall@5 on a 50-question subset — the largest single improvement measured so far, and a candidate for a real mode.
- The LongMemEval-S dataset is not vendored (278 MB); the benchmark takes a `--dataset` path.

## [0.6.1] — 2026-07-30

Hardening from a post-release verification pass over 0.6.0. That release's own suite reproduced cleanly (850 passed) and its core zero-loss mechanism verified correct — both extraction limits are `None`, the cursor advances only through included turns, and raw-index failure still blocks it. But nine claims in its two design documents were not fully satisfied by the code. Each is now fixed with a regression test; the suite is 879 passed.

The fixes were themselves put through two adversarial review rounds, which caught a self-inflicted data-loss risk in the first retry-ceiling design and a false-accept in the first compile gate. Both were corrected before release; `MEMORY-COMPILER-REVIEW-AND-REMEDIATION-PLAN.md` records the reasoning inline (PR01–PR09).

### Fixed

- **The authoritative transcript archive is now fsynced before publication.** 0.6.0 fsynced the daily log and the cursor but published the archive with a plain write plus rename — so a power loss could leave a cursor that had consumed turns the archive no longer contained. The one file the design treats as authoritative was the only one without the guarantee.
- **A corrupt pending-flush marker no longer halts every future capture.** The loader raised on any unusable record and both hooks spawn nothing when it does, so a single bad file stopped all raw indexing and summarization for every session indefinitely. Unusable records are quarantined as `.corrupt` and the queue keeps draining.
- **Flush retries are bounded.** `MAX_FLUSH_ATTEMPTS` retires a hopeless job as `.exhausted` instead of letting every capture hook relaunch it forever, and jobs carry an explicit `created_at` so the documented oldest-first order is real rather than a sort over random UUIDs. Attempts are counted by the worker that actually ran and failed — on a non-zero exit or an unhandled exception — never when the hook hands the job out. A job whose process was never created keeps its full budget, so a hook crash or a failed spawn cannot silently exhaust and discard work that never ran once.
- **Duplicate flush workers are suppressed by a soft lease.** `SessionEnd` and `PreCompact` firing back to back for one session could each launch a worker for the same job. A handed-out job now records `spawned_at` and is skipped while the lease is live. The marker is never renamed or hidden, so an expired lease always re-offers the job and a confirmed failure releases it immediately — a worker that never started costs a delayed retry, never a lost one.
- **A transient I/O error no longer looks like corruption.** An unreadable pending marker is left in place for the next run, and a failed quarantine rename never falls back to deleting it. The marker is the only record of the session, cursor, and archive path, so destroying it on a sharing violation would lose the job outright.
- **Set-aside daily logs are no longer reported as "up to date".** Once every remaining source hit the retry ceiling, the compiler printed a success message and exited 0 for logs it had never compiled. They are now named on stderr and the command exits non-zero while any exist — without re-attempting them, so the repeated LLM cost stays gone.
- **The Chroma active-store migration marker is fsynced.** Without it a crash could make the artifact moves durable while the marker was still cached, leaving a mixed layout that the next run refuses as ambiguous — permanently wedging the store the crash-resume logic existed to recover.
- **A legitimate no-op compile no longer retries forever.** The mutation gate accepted only a source-anchored article change, so a daily log already covered by existing articles never recorded its hash: it recompiled every run at LLM cost while the command stayed permanently red. A credited `knowledge/log.md` entry now also counts, and `MAX_COMPILE_ATTEMPTS` bounds retries the way `ingest.py` already did.
- **A failed daily embed leaves a repair record.** The per-date lock provides mutual exclusion, not atomicity, so the Markdown can land while indexing fails. That stays non-fatal by design, but it now records `stale_daily_index` for `reindex.py --daily` instead of only writing a log line.
- **Two distinct session IDs can no longer share one archive.** Unsafe IDs were collapsed character-by-character, so a second session mapping to the same name was rejected as divergent and could never be archived. Safe IDs (Claude's UUIDs) still pass through verbatim, so no existing archive is renamed.
- **Bounded transcript extraction honors its ceiling for the first turn.** A limit smaller than the first turn returned that whole turn and advanced the cursor past it. Unreachable in production — no caller passes a limit — but it contradicted the documented contract.
- **The session-start update check no longer depends on bare `uv`.** F11 removed that dependency from the capture path but not from here, where the failure is swallowed, so update checks simply stopped happening in restricted shells.

## [0.6.0] — 2026-07-28

Sessions can now be recovered and searched without relying on a fixed-size summary window. The original transcript remains authoritative, while summaries continue to provide a readable daily history.

### Added

- **Zero-loss transcript archive and search.** `PreCompact` and `SessionEnd` archive the original Claude JSONL byte-for-byte and independently index message text, tool inputs, tool results, URLs, identifiers, and exact references.
- **Historical transcript backfill.** `scripts/backfill_transcripts.py` discovers and indexes previous Claude sessions, with support for selecting individual session IDs.
- **Durable flush retries.** Detached flush work is recorded before launch, survives process and power failures, and is retried without advancing the transcript cursor until every required stage succeeds.

### Changed

- **Transcript extraction no longer defaults to 30 turns.** Fresh turns are consumed oldest-first without a fixed limit; explicitly bounded windows advance only through complete included turns.
- **Chroma storage uses a guarded active layout.** Legacy stores migrate under a lock with crash-resume markers, while ambiguous mixed layouts fail instead of silently selecting incomplete data.
- **Raw retrieval exposes complete evidence.** Search results can be expanded through `get_raw_daily_chunk` to retrieve the full unclipped indexed record.

### Fixed

- Prevented cursor advancement when transcript archiving, raw indexing, summary persistence, or durable cursor storage fails.
- Replaced delete-before-write vector updates with staged source replacement for code, articles, daily logs, and transcripts, preserving the last searchable generation on failure.
- Serialized compiler, state, daily-log, and per-session writers so concurrent hooks and reindex processes cannot clobber each other.
- Made ingestion, compilation, Whisper, upgrade, and child-process commands report non-zero exits honestly instead of recording failed work as successful.
- Reconciled deleted and emptied sources so stale code, article, daily, and transcript chunks no longer remain searchable.
- Blocked viewer and MCP path traversal, disabled executable raw Markdown HTML, and added a restrictive nonce-based Content Security Policy.

### Tests

- Added regression coverage for transcript completeness, archive integrity, cursor concurrency, durable retries, staged replacement, migration recovery, stale-source reconciliation, subprocess failures, traversal, and stored XSS. The complete suite passes 850 tests.

## [0.5.0] — 2026-07-12

Fixes for defects found while comparing this engine against [TencentDB Agent Memory](https://github.com/TencentCloud/TencentDB-Agent-Memory), plus the duplicate-detection mechanism it had and this one lacked. Its layered-memory half is largely what this engine already does; its context-offload half needs host hooks that rewrite the live message array, which Claude Code does not expose. What transferred is the *principle* that a lossy summary must ship a handle back to the full text — applied here to compiled-truth excerpts.

### Fixed

- **compiled-truth had collapsed to 8 of 678 articles.** Entries were full article bodies, and at a ~4,000-char mean a 40,000-char budget fit almost nothing — the priority scoring was choosing between a handful of verbose articles instead of ranking the knowledge base. Entries are now capped to a 1,200-char excerpt (`MAX_ARTICLE_CHARS`, `--max-article-chars 0` to disable) carrying a `get_article(slug)` pointer to the full text. 8 → 37 articles in the file; ~1.5 → 18 in the session-start injection.
- **The session-start heading lied.** It read "Compiled Truth (all current knowledge)" while injecting the top 25%, so the agent believed it had the whole KB and skipped `search_knowledge`. Heading and truncation notice now state what is and isn't included.
- **Duplicate and per-turn flushes.** `settings.local.json` bound the flush hook to `Stop` (fires every assistant turn) and duplicated the `PreCompact` binding. Both removed; `settings.json` already wired `SessionEnd` and `PreCompact` correctly.
- **Overlapping flush windows.** Every flush re-read the last 30 turns of the whole transcript, so PreCompact and SessionEnd re-summarized the same turns into duplicate daily-log entries. New per-session turn cursor (`flush_cursor.py`) advances only after a flush succeeds, so a failed flush retries its window instead of losing it.
- **Flush sentinels were substring-matched.** A real summary that merely *mentioned* `FLUSH_OK` was discarded and replaced with "Nothing worth saving" — and sessions working on this compiler mention it constantly. Now matched as a prefix of the stripped response.
- **`compile.py`'s prompt said "one of the six"** memory types while listing all eight, contradicting `config.MEMORY_TYPES`. A drift-guard test now fails if the prompts and the config taxonomy disagree.

### Added

- **`dedup.py` — near-duplicate detection.** All-pairs cosine sweep over the article vectors already in Chroma; zero LLM, zero network, zero cost. The compiler prompt had always *asked* the LLM not to create near-duplicates; nothing ever checked. It had not been working: the live KB held byte-identical articles under two slugs, three HeyGen v3 articles, and three CSRF articles. Surfaced as the `near_duplicate` lint check. Deliberately does not auto-merge — choosing which facts survive a merge is not a decision to automate.
- **Duplicate prevention at compile time.** `compile.py` and `ingest.py` now name the existing articles a source is semantically closest to ("prefer UPDATING one of these"), instead of telling the model to scan a 678-line index. The source is chunked before embedding, since the embedder truncates at 256 tokens and would otherwise see only the first session of a daily log.
- **Stale-vector detection and pruning.** Deleting or renaming an article left its embedding behind, so `search_knowledge` could return a slug that `get_article` cannot open. `dedup.py --prune-stale` removes them; surfaced as the `stale_vector` lint check. Six were found and pruned in this repo.

## [0.4.1] — 2026-07-11

### Fixed

- **`upgrade.py` no longer exits non-zero on Windows.** The final "Upgrade complete" line and the progress lines use non-ASCII glyphs (arrow, ellipsis). On a Windows cp1252 console these raised `UnicodeEncodeError` on the closing print — *after* the upgrade had already fully succeeded — corrupting the exit code to 1 and tripping the skill's failure path (and any auto-upgrade wrapper that checks the return code). `sys.stdout`/`stderr` are now reconfigured to UTF-8 with `errors="replace"` at startup (guarded for non-reconfigurable streams), so glyphs render on capable terminals and un-encodable ones degrade to a replacement char instead of crashing.


## [0.4.0] — 2026-07-11

Four improvements adapted from [Graphify](https://github.com/Graphify-Labs/graphify)'s code-intelligence graph — the ideas it had that this engine lacked, filtered to what fits a curated + retrieval hybrid (its "no embeddings" thesis and multi-LLM backends were deliberately *not* adopted). All four are pure-Python and add zero LLM cost.

### Added

- **Retrieval-outcome feedback loop** — `scripts/retrieval_feedback.py` + `record_retrieval_outcome` MCP tool (knowledge server) + `scripts/reflect.py`. The one signal time-based confidence decay can't capture: *was an article actually useful when retrieved?* The agent marks a retrieval `useful` / `dead_end` / `corrected`; outcomes are recency-weighted (45-day half-life) and feed a new `WEIGHT_FEEDBACK` axis in `compile_truth.py` priority scoring. Backward-compatible: an unrated article scores a neutral `0.5`, so the relative ranking of never-rated articles is unchanged. `reflect.py` aggregates the store into `knowledge/LESSONS.md` (trusted vs. contested articles); `kb_health` gains a `feedback` block surfacing the most-contested articles for review. Graphify's `save-result` / `reflect` pattern.
- **Inline rationale nodes** — the call-graph parser (`parsers/call_graph.py`) now lifts design-intent comments (`// WHY:`, `// HACK`, `// TODO`, `// FIXME`, `/** @deprecated */`, and 5 more tags) out of `src/**/*.php` and attaches them to the method or class they annotate. `unified_graph.py` materializes them as `note:<file>:<line>` leaf nodes with `annotates` edges (degree-1, so they cluster into their owner's Leiden community without adding hub noise). Surfaced via a new `find_rationale(tag, query)` MCP tool and an **Inline Rationale** section in `get_file_deps`. Answers "where are the known hacks / deprecations / TODOs?" and gives `trace_route` the *why* next to the *what*.
- **`trace_path(from_node, to_node)` MCP tool** (code-intel server) — shortest connection between any two unified-graph nodes via BFS over the undirected projection, with each hop annotated by edge kind / relation / confidence. Answers "how is this controller symbol related to that article?" — complements `get_unified_neighbors` (radius around one node) by returning the actual chain *between* two.
- **`merge_order_risk(base, branches)` MCP tool** (code-intel server) + `scripts/merge_risk.py`. For this project's chronically-dirty-`main` + many-worktrees reality: auto-detects branches ahead of `base` (skipping `backup/`/`archive/`/`wip/` noise), diffs each, maps changed files into unified-graph communities, and reports **direct file conflicts** (same file on 2+ branches — git *will* conflict) and **community-overlap risk** (different files in the same semantic cluster — a coupling risk plain git can't see). Detects **stacked branches** via `git merge-base --is-ancestor` so a child restating its parent's files isn't a false conflict. Graphify's `prs --conflicts` signal.

### Changed — richer, more automatic context surface

Prompted by "is the compiler actually being called enough, and is what it returns useful?":

- **`trace_route` collapses entity accessor noise** — childless getter/setter calls to `\Entity\` classes (`User::setEmail`, `getId`, …) folded into one summary line per parent, so the architecturally-meaningful service/repository hops aren't buried. New `collapse_accessors` param (default True) on the tool.
- **Auto-injection hook now surfaces the knowledge base** — `hooks/user-prompt-submit.py` previously injected code-intel *only* when the prompt named a concrete file/route/class; a conceptual "why/decision/how" prompt got nothing. It now also runs a `search_knowledge` (hybrid) when the prompt matches conceptual triggers and injects the top curated-KB matches — closing the gap where the KB was never auto-surfaced.
- **Auto-injection hook adds related code** — when a file is named it now also injects semantically-related code (`search_codebase`), excluding the named file and sibling-worktree/vendor duplicates. `get_file_deps`' inline-rationale section now parses just the one named file (a ~ms tree-sitter pass) instead of the whole call graph, so the per-prompt hook stays cheap. (`impact_of_change` was intentionally left OUT of the hook — in a fresh cold process it forces a whole-graph parse for niche value; call it on-demand instead.)

### Tests

- ~55 new tests (`test_retrieval_feedback.py`, `test_rationale.py`, `test_trace_path.py`, `test_merge_risk.py`, `test_trace_route_collapse.py`, `test_prompt_hook_triggers.py`) plus a rationale PHP fixture. `test_integration.py`'s file-deps timing test now warms the call-graph cache (a new `get_file_deps` dependency). All pure-Python (no network/Chroma).

### Notes

Every finding from an adversarial review of this release was fixed before merge: summary-first `@deprecated` docblocks (per-line scan), docblock attribution from the comment's end line, uppercase-only bare tags (no "Note that…" false positives), proportional weight rebalance (unrated-article ranking provably preserved), corrupt-feedback-store backup instead of clobber, stacked-branch ancestry, and the `get_file_deps` cold-process latency regression (disk-cached parse).

## [0.3.1] — 2026-06-17

Three features cherry-picked from the [obsidian-wiki](https://github.com/Ar9av/obsidian-wiki) LLM-wiki framework — the ideas it had that this engine lacked. All three are pure-Python and add zero LLM cost. Plus a Windows quality-of-life fix for the flashing `claude` console window.

### Added

- **Multi-agent history mining** — `scripts/import_agent_history.py` + `scripts/agent_adapters/` (registry mirroring `source_handlers`). Reads Codex (`~/.codex/sessions`) and other Claude Code projects (`~/.claude/projects`) transcript stores, normalizes each session to ingestible markdown under `knowledge/imported/<agent>/`, and feeds the existing `ingest.py` pipeline. Project-scoped by `cwd`, idempotent (content-hash skip), `--dry-run`/`--since`/`--limit`/`--project all` flags. Closes the blind spot where work done through agents other than this project's Claude Code never reached the KB. The adapter registry is the extension point for more agents (Hermes deferred — format unconfirmed). Adds the `imported-agent-history` source group to `sources.yaml.example`.
- **Wikilink backfill** — `scripts/crosslink.py`. Scans articles for unlinked prose mentions of other articles' titles/aliases and appends `[[wikilinks]]` to `### Related Concepts` (graph-safe against the path-based wikilink format; no inline prose rewriting). Conservative whole-word case-insensitive matching, masks frontmatter/code/existing links, dry-run by default (`--apply` to write). Densifies the graph feeding `compiled-truth.md` scoring, `get_unified_neighbors`, and Leiden communities.
- **Graph exports** — `scripts/export_graph.py`. Serializes the unified knowledge graph to GraphML (Gephi/yEd), Neo4j Cypher, a self-contained interactive HTML viewer (vis-network via CDN), or raw JSON. CLI `--format`/`--out`; default output under `knowledge/exports/`.

### Fixed

- **Flashing `claude` console window on Windows** — `flush.py`, `compile.py`, `ingest.py`, and the whisper spawners (`enhance.py`, `expand_query.py`) launched the `claude` CLI via `subprocess` without `CREATE_NO_WINDOW`, so each spawn allocated a visible console window (most visibly on every session-end flush). The Python launcher in `session-end.py`/`pre-compact.py` already suppressed its own window, but the grandchild CLI did not inherit it. All five subprocess spawners now pass a shared `NO_WINDOW_CREATIONFLAGS` (defined in `config.py`; `CREATE_NO_WINDOW` on win32, `0` no-op elsewhere). The Agent-SDK spawners (`canary.py`, `lint.py`, `query.py`) are unaffected by this fix — they spawn through the SDK, which does not expose `creationflags`.

### Tests

- 53 new tests (`test_import_agent_history.py` ·12, `test_crosslink.py` ·23, `test_export_graph.py` ·18), all pure-Python (no network/Chroma). Full suite otherwise unchanged.

## [0.3.0] — 2026-06-16

### Changed

- feat(release): add one-command release helper (scripts/release.py)

## [0.2.0] — 2026-06-16

Per-task code-intelligence context. The knowledge base already had a strong "USE FIRST" directive + deferred-tool unlock at session start; the code-intel MCP did not, so its tools were rarely reached for. This release closes that asymmetry and adds automatic, per-prompt context injection.

### Added

- **UserPromptSubmit auto-context hook** — `hooks/user-prompt-submit.py`. Regex-detects file paths, Symfony routes (`GET /x`), PascalCase classes, and Stimulus controllers in the user's prompt, resolves them to repo paths, and injects the matching code-intel builder output (`get_file_deps` / `trace_route`) under an "Auto-fetched code intelligence" heading. The expensive `mcp_server` import only happens on a match, so conversational prompts pay only the regex cost (~0). All failures degrade to empty context — the hook never blocks or breaks a turn. Wire it in the host project's `.claude/settings.json` under a `UserPromptSubmit` hook.

### Changed

- **`hooks/session-start.py`** — now injects a "Use Code Intelligence before touching code" block, the structural twin of the existing KB directive: its own one-call `ToolSearch` unlock for the code-intel tools plus a trigger table (`get_file_deps` before editing, `trace_route` for request flow, `impact_of_change` before merging, `get_template_graph` before Twig changes).

### Notes

- The auto-context hook is opt-in per project: add the `UserPromptSubmit` entry to that project's `.claude/settings.json`. The session-start directive needs no wiring — it ships inside the existing session-start hook output.

## [0.1.0] — 2026-04-27

First versioned release. Establishes the upgrade contract (`VERSION` + `check_update.py` + `upgrade.py` + `/memory-compiler-upgrade` skill) and ships the SocratiCode-inspired capability port.

### Added

- **Live file watcher** — `scripts/watch.py` debounces filesystem events by 2s and routes them to `reindex_articles` / `reindex_daily` / `index_codebase.reindex_single`.
- **Cross-project linked search** — `MEMORY_COMPILER_LINKED_PROJECTS` env var. `search_knowledge(..., include_linked=True)` fans out via vector search to sibling project Chroma stores and RRF-merges results, tagging each hit with a `project` label.
- **Cross-process locking** — `chroma_lock.chroma_write_lock()` (filelock-backed) wraps every Chroma upsert/delete. One lock per collection under `knowledge/chroma/.locks/`. 60s default acquisition timeout via `CHROMA_LOCK_TIMEOUT_SECONDS`.
- **Resumable, interruptible ingest** — `ingest_state` module writes atomic per-file status snapshots and polls a stop flag at every file boundary.
- **`list_sources` MCP tool** — surfaces the source-group catalog with descriptions and chunk counts (analogous to SocratiCode's `codebase_context`).
- **`kb_health` MCP tool** — one-shot diagnostic combining vector store sizes, articles by memory type, broken `[src:]` anchor count, quarantine count, and last-ingest timestamp.
- **`ingest_status` / `ingest_stop` MCP tools** — live progress + cooperative cancellation for the ingest pipeline.
- **`get_circular_dependencies` MCP tool** — iterative Tarjan SCC over the resolved call graph; supports `scope='all' | 'php' | 'js' | 'vendor-excluded'`.
- **Mermaid output** — `trace_route` and `impact_of_change` accept `output_format='mermaid'` for flowchart rendering.
- **Source-group descriptions** — `SOURCE_PATTERNS` carries an LLM-facing description per group; surfaced as `source_description` on every `search_codebase` result.
- **`MEMORY_COMPILER_EXTRA_EXTENSIONS`** env var — adds custom file extensions to the codebase indexer (scoped to `src/`, `assets/`, `templates/`, `config/` to avoid walking `vendor/`).
- **Upgrade mechanism** — `VERSION` file, `scripts/check_update.py` (cached + snooze-aware version probe against the remote), `scripts/upgrade.py` (`git fetch` + `reset --hard` + `install.py` rerun), `~/.claude/skills/memory-compiler-upgrade/SKILL.md` for the user-facing prompt.

### Changed

- `search_knowledge` accepts `include_linked: bool` and forwards to the linked-search path when set.
- `index_codebase.SOURCE_PATTERNS` now stores `(file_type, [globs], description)` tuples and is extended at runtime with `MEMORY_COMPILER_EXTRA_EXTENSIONS` entries.
- `hooks/session-start.py` injects an `## Update Available` block when `check_update.py` reports `UPGRADE_AVAILABLE`. The block tells the agent to run `/memory-compiler-upgrade` to handle the prompt.

### Notes

- All linked projects must use the default Chroma embedder (bundled ONNX MiniLM). The cross-project fan-out is vector-only — cross-process BM25 indexes are intentionally not exposed.
- `kb_health` against the AiTutor knowledge base surfaced 1573 broken `[src:]` anchors and 89 articles missing a valid `type:` value at first run — real signal, not noise.
- Validation: 359/359 non-whisper tests pass. The two whisper failures predate this release.
