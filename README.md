# Hamer

<img src="assets/mark-forge.png" alt="Hamer logo: a hammer forging a database" width="160">

[![Version: 0.1.0-beta.3](https://img.shields.io/badge/version-0.1.0--beta.3-ff5c6c)](package.blood)
[![License: MIT](https://img.shields.io/badge/license-MIT-8ab4ff)](LICENSE)
[![Built with Blood](https://img.shields.io/badge/built%20with-Blood-ff5c6c)](#requirements)
![SQLite](https://img.shields.io/badge/SQLite-embedded-8ab4ff)
![Protocol: MCP](https://img.shields.io/badge/protocol-MCP-ffd3a1)

**Harness Memory** is a self-hosted, shared memory system for coding agents.
Hamer connects Codex, Claude Code, and OpenCode to one local SQLite store,
with scoped automatic recall, an MCP interface, and a web dashboard.

**Current release:** `0.1.0-beta.3`. This is a beta release; expect rough
edges and back up your database before upgrades or experiments.

> Hamer is written in [Blood](https://github.com/blood-lang/blood). The
> project/package is named `hamer`; its current Blood source namespace keeps
> the compatibility identifier `blood_agent_memory`.

## Why Hamer

Coding agents work across sessions and tools, but useful decisions and project
facts are often trapped in separate transcripts. Hamer provides a small shared
memory layer that can be self-hosted and inspected:

- **Shared:** Codex, Claude Code, and OpenCode can use the same SQLite database.
- **Scoped:** project memories stay in their project; opt-in global memories
  can be recalled alongside the active project.
- **Automatic:** host hooks retrieve relevant context on prompt submission.
- **Inspectable:** a local dashboard shows memories, revision history,
  proposals, branches, and relationship graphs.
- **Lean:** automatic recall defaults to local deterministic ranking with no
  extra service; semantic search and consolidation are opt-in and loopback-only.
- **Reviewable:** ingestion produces proposals that require explicit review;
  it does not silently save every conversation.

## How it works

![Hamer architecture: agent hooks and MCP share scoped SQLite memory, which is inspected in the local dashboard](docs/hamer-architecture.svg)

1. A host hook receives the current prompt and project directory.
2. Hamer resolves the active scope, reads a bounded candidate set from SQLite,
   and ranks it locally, optionally blending cached Ollama embeddings when
   semantic recall is enabled. Global memories are included only in
   global-plus-project mode.
3. The hook returns a short, clearly marked reference context to the host.
   A scope guard prevents other project memories from being injected.
4. The agent can also use Hamer's MCP tools for explicit reads and writes.
5. The loopback dashboard reads the same database for inspection and review.

The hook is read-only, fail-open, and bounded by default to four memories and
1,200 context characters. It does not store transcripts.

## Features

- Scoped memories, provenance, revision history, soft deletion, and relations.
- Strict scope isolation by default, with opt-in global + active-project recall.
- Automatic recall adapters for Codex, Claude Code, and OpenCode.
- Optional local semantic recall backed by cached Ollama embeddings.
- MCP tools for memory operations across supported agent hosts.
- Revision-checked writes and isolated branch preview, merge, abort, and rebase.
- Loopback-only dashboard and JSON API with search, history, graph, proposal
  review, and branch review.
- Labelled retrieval evaluation, episode ingestion, redaction, and
  reviewable distillation proposals.
- Schema migration, backup, restore, and health/status commands.

## Requirements

- [Blood 0.0.23](https://github.com/blood-lang/blood) to check, test, and build.
- Python 3 for the optional automatic-recall hook adapters.
- Optional: [Ollama](https://ollama.com) on loopback for semantic recall and
  memory consolidation.
- SQLite is embedded by the Blood runtime; no separate database service is
  needed for local single-user use.

## Build and run

```sh
umask 077
blood check
blood test
blood build -o hamer

BAM_DB=./hamer-memory.db ./hamer init
BAM_DB=./hamer-memory.db ./hamer serve --port 8787
```

The dashboard binds to `127.0.0.1` only. Keep the process umask at `077` so
SQLite WAL sidecars are private. The main database is forced to mode `0600`.
Hamer has no network authentication or TLS; do not expose it to untrusted
networks. Scope is a data filter, not an authorization boundary.

## Agent setup

Build Hamer and use the absolute path to the executable and repository in each
host configuration. Full examples, including MCP setup, are in
[`config.md`](config.md).

### Codex

Merge [`hooks/codex-hooks.json`](hooks/codex-hooks.json) into the project's
`.codex/hooks.json` or your user-level hooks file. Replace the example hook
script path, keep existing hooks, and review/trust the command in Codex.

### Claude Code

Merge [`hooks/claude-settings.json`](hooks/claude-settings.json) into
`.claude/settings.json` or your user-level settings. Replace the example hook
script path and preserve existing settings. Claude Code still needs its own
model-provider authentication.

### OpenCode

Copy [`hooks/opencode-plugin.js`](hooks/opencode-plugin.js) and
[`hooks/auto_recall.py`](hooks/auto_recall.py) into `.opencode/plugins/`,
preserving their sibling relationship. For semantic recall, also copy
[`hooks/semantic_memory.py`](hooks/semantic_memory.py) and
[`hooks/semantic_storage.py`](hooks/semantic_storage.py) and
[`hooks/semantic_ollama.py`](hooks/semantic_ollama.py) alongside them.
Without these optional files, lexical recall still works. Restart OpenCode
after installing.

For every host, point `BAM_DB` to the same private database and use a concrete
project scope. Set `BAM_SCOPE` explicitly or create a `.bam-scope` file at the
project root.

## Scoped recall

Recall is strict by default:

```sh
BAM_DB=./hamer-memory.db ./hamer recall \
  --scope repo:my-project --include-global true --limit 20
```

With `--include-global true`, a project query returns that project's memories
plus `global` memories. It does not return memories from other projects.
Global-only queries remain global-only. Empty scopes are intentionally broad,
so hooks always resolve a concrete scope before recalling.

## Ingestion and review

Ingestion is explicit. Episodes are redacted before storage, and distillation
creates pending proposals rather than active memories. Review proposals in the
dashboard or through the CLI before promotion. Redaction uses conservative
pattern matching and cannot guarantee that every secret format is detected;
inspect proposed content before promoting it.

## Semantic recall and consolidation

Semantic retrieval is optional and stays on the local machine. Hamer uses
Ollama's loopback API and stores revision-keyed embeddings in the same SQLite
database. Without a local model configured, automatic recall keeps using its
existing deterministic lexical ranking.

```sh
ollama pull embeddinggemma-2:270m
ollama pull gemma3:1b
export BAM_DB=./hamer-memory.db
export BAM_EMBED_MODEL=embeddinggemma-2:270m

python3 hooks/semantic_memory.py index \
  --scope repo:my-project --include-global
python3 hooks/semantic_memory.py search \
  --scope repo:my-project --include-global \
  --query "where is durable project state stored?"
```

Set `BAM_SEMANTIC_MODEL=embeddinggemma-2:270m` in an agent host's environment
to enable semantic ranking in automatic recall. `BAM_OLLAMA_URL` defaults to
`http://127.0.0.1:11434`; non-loopback endpoints are rejected. `BAM_OLLAMA_TIMEOUT`
sets the CLI request timeout. Automatic recall has its own 1.5-second
`BAM_SEMANTIC_HOOK_TIMEOUT` fail-open budget. `BAM_SEMANTIC_AUTOINDEX_LIMIT`
optionally embeds a small number of new or revised memories during recall.
Explicit indexing avoids model work on the prompt path.
Search scans the active scope and optional global scope in pages. Memories
without current embeddings remain eligible through lexical ranking. Indexing
processes up to 2,000 memories per call; use the returned `next_offset` with
`--offset` to index older pages. Run indexing again after concurrent changes
to ensure pages have not shifted.

The MCP `recall` tool also accepts `"semantic": true` when the host config sets
`BAM_EMBED_MODEL` and `BAM_SEMANTIC_COMMAND` to the local helper's `mcp-search`
command. Semantic MCP recall can index up to 32 recent memories on demand;
explicit indexing gives predictable coverage and latency.

Consolidate new, unprocessed episodes into proposals with a small local chat
model:

```sh
ollama pull gemma3:1b
export BAM_CONSOLIDATE_MODEL=gemma3:1b
python3 hooks/semantic_memory.py consolidate \
  --scope repo:my-project --agent codex
```

Consolidation requires the model to cite at least two episode IDs and leaves
every proposal pending for human review; IDs alone do not prove the content is
supported. Source episodes are checked again before writing and promotion.
Deleting or purging source evidence rejects dependent pending proposals.
Recent episodes overlap later batches; to reconsider older retained episodes,
use `consolidate --scope repo:my-project --replay-after 0`. Replay can create
duplicate proposals. The Ollama model has its own license and resource
requirements separate from Hamer's MIT license.

## Backup and restore

Stop all processes using the database before making an offline backup:

```sh
./hamer backup --out ./hamer-memory.db.backup
chmod 600 ./hamer-memory.db.backup

BAM_DB=./hamer-restored.db ./hamer restore \
  --from ./hamer-memory.db.backup
```

The backup command copies the SQLite file and is not an online backup
procedure. Do not copy only the main file while SQLite may have uncheckpointed
WAL contents.

## Development

```sh
blood check
blood test
blood build -o /tmp/hamer
python3 -B -m unittest hooks.test_auto_recall hooks.test_semantic_memory -v
```

See [`eval/report.md`](eval/report.md) for retrieval metrics.

## Security

- Every process with database access is inside the same trust boundary.
- Memory and proposal content is untrusted reference data; it may be stale or
  contain prompt injection. Review it and verify against current files.
- The dashboard API rejects foreign-origin and cross-site requests.
- Deletion is soft-delete; revisions and backups may retain old content.
- Store the database and backups in a private directory accessible only to the
  service user.

## License

Hamer is licensed under the [MIT License](LICENSE).
