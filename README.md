# Hamer

**Harness Memory** is a self-hosted, shared memory system for coding agents.
Hamer connects Codex, Claude Code, and OpenCode to one local SQLite store,
with scoped automatic recall, an MCP interface, and a web dashboard.

**Current release:** `0.1.0-beta.1`. This is a beta release; expect rough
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
- **Lean:** automatic recall uses local deterministic ranking, without an
  embedding service or an LLM call.
- **Reviewable:** ingestion produces proposals that require explicit review;
  it does not silently save every conversation.

## How it works

![Hamer architecture: agent hooks and MCP share scoped SQLite memory, which is inspected in the local dashboard](docs/hamer-architecture.svg)

1. A host hook receives the current prompt and project directory.
2. Hamer resolves the active scope, reads a bounded candidate set from SQLite,
   and ranks it locally. Global memories are included only in global-plus-
   project mode.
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
preserving their sibling relationship. Restart OpenCode after installing.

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
python3 -B -m unittest hooks.test_auto_recall -v
```

See [`eval/report.md`](eval/report.md) for retrieval metrics and
[`tasks/STATUS.md`](tasks/STATUS.md) for implementation evidence and known
limitations.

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
