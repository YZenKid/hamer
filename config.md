# MCP setup

The server uses stdio. Build the executable and use its absolute path in each
host configuration so the client does not depend on its inherited `PATH`.
Set `BAM_DB` to choose the SQLite database; otherwise it uses
`./blood-memory.db`.

Start each MCP host with a private process umask (`077` on POSIX
systems). SQLite creates `-wal` and `-shm` sidecars using that umask. For
OpenCode, restart its background service after changing the umask so the MCP
server inherits the private setting. The main database file is independently
restricted to mode `0600`.

## Codex

Add this to the Codex MCP configuration:

```toml
[mcp_servers.hamer]
command = "/absolute/path/to/hamer"
args = ["mcp"]
cwd = "/absolute/path/to/hamer"

[mcp_servers.hamer.env]
BAM_DB = "/absolute/path/to/blood-memory.db"
```

## Claude Code

Add this server to `.mcp.json`:

```json
{
  "mcpServers": {
    "hamer": {
      "command": "/absolute/path/to/hamer",
      "args": ["mcp"],
      "cwd": "/absolute/path/to/hamer",
      "env": {
        "BAM_DB": "/absolute/path/to/blood-memory.db"
      }
    }
  }
}
```

Verified with Claude Code CLI `2.1.358` (MCP stdio, `.mcp.json`) against the
same SQLite DB as Codex and OpenCode: Claude wrote `repo:claude-smoke`, Codex
read those memories and wrote `from-codex` into that scope, and Claude read
`from-codex` back. Claude Code requires its own model provider authentication
(Anthropic API key, OAuth login, or a compatible gateway); the MCP server
itself does not require any model provider.

## OpenCode

Add this entry to `opencode.json`:

```json
{
  "mcp": {
    "servers": {
      "hamer": {
        "type": "local",
        "command": ["/absolute/path/to/hamer", "mcp"],
        "environment": {
          "BAM_DB": "/absolute/path/to/blood-memory.db"
        },
        "cwd": "/absolute/path/to/hamer"
      }
    }
  }
}
```

Verified with OpenCode v2.6.7: a real `opencode run` session loaded this
`mcp.servers` entry and invoked `hamer.remember` in the default
Code Mode. Set `"codemode": false` on the server entry if you prefer direct
tool names (for example `hamer_remember`) instead of Code Mode.
`opencode mcp list` may show no configured server before a project/session has
initialized integrations; the real session above still started the server.

## Scopes

Scopes are caller-defined strings; choose a stable name for the data boundary
you want:

- `global`: personal memories shared across projects.
- `repo:thebloods`: memories specific to this repository.
- `project:billing`: memories for one named project.

Use the same scope for remember, recall, update, and related-memory operations.
Different scopes remain isolated. Recall is strict by default.

For automatic global + active-scope recall, set `include_global: true` on the
MCP `recall` call or pass `--include-global true` to the CLI. When `scope` is a
project scope such as `repo:thebloods`, the result includes memories from that
scope plus `global`, while other project scopes stay excluded. `scope: "global"`
returns only global memories, and an empty `scope` still spans all scopes.
Query, kind, agent, limit, and ranking filters apply to the combined result.
The default is `false`, preserving strict scope isolation for existing callers.

## Automatic recall hooks

The optional hooks retrieve up to four relevant memories before each user
prompt, using the active project scope plus `global`. By default retrieval is
local and deterministic; it does not call an embedding service or an LLM.
Candidates are read directly from the configured SQLite database with a short
read-only cache, ranked locally by query-term coverage with higher weight on
title, tags, exact phrases, and project-scope memories, and filtered by a
minimum relevance threshold. Semantic ranking is opt-in below and stays on
loopback. If direct SQLite read is unavailable, the hook falls back to the CLI
and applies the same ranking and scope guard. Recall failures are fail-open and
do not block the agent. Memory is injected as untrusted reference data, never
as higher-priority instructions.

The default budget is 1,200 context characters total, at most 420 characters
per memory, a 1,200-character query, and a 1.5-second CLI timeout (OpenCode
adds a 2-second outer timeout). Set `BAM_RECALL_CONTEXT_CHARS` to tune the
context budget from 200 to 4,000 characters. `BAM_BIN` can point to the
absolute `hamer` executable; otherwise it must be on the host's
`PATH`. The host process must also have the correct `BAM_DB` in its environment.
Direct SQLite reads use `BAM_DB` when set or `<cwd>/blood-memory.db` otherwise;
keep `BAM_DB` identical between the host, MCP server, and dashboard.

### Optional local semantic recall

Semantic recall uses the local Ollama API and a revision-keyed embedding cache
in the Hamer SQLite database. It is disabled unless `BAM_SEMANTIC_MODEL` is set.
Without it, hooks use the deterministic local lexical ranker and do not contact
Ollama.

Install and index once per scope:

```sh
ollama pull embeddinggemma-2:270m
BAM_DB=/absolute/path/to/blood-memory.db \
  BAM_EMBED_MODEL=embeddinggemma-2:270m \
  python3 /absolute/path/to/hamer/hooks/semantic_memory.py index \
    --scope repo:my-project --include-global
```

Add `BAM_SEMANTIC_MODEL=embeddinggemma-2:270m` to the agent host environment
to use cached embeddings during automatic recall. New or revised memories can
be reindexed with the same command. Set `BAM_SEMANTIC_AUTOINDEX_LIMIT` to a
small positive number to embed a bounded number of missing entries during
recall; leave it at zero to avoid model work on the prompt path.
`BAM_OLLAMA_URL` defaults to `http://127.0.0.1:11434` and rejects non-loopback
URLs, so memory text is not sent to a remote embedding service.
The hook uses a fail-open 1.5-second model timeout by default; tune it with
`BAM_SEMANTIC_HOOK_TIMEOUT`. Keep autoindex disabled for predictable prompt
latency, then run the explicit index command after adding or editing memories.
Indexing processes at most 2,000 candidates per call; repeat with `--offset`
set to the returned `next_offset` to cover older pages. Search scans scope
pages and uses lexical scores for memories without a current embedding, so
large scopes can take longer even with cached embeddings.

For MCP clients, add these environment variables to the existing Hamer server
entry:

```text
BAM_EMBED_MODEL=embeddinggemma-2:270m
BAM_SEMANTIC_COMMAND=python3 /absolute/path/to/hamer/hooks/semantic_memory.py mcp-search
```

Then call the existing `recall` tool with `"semantic": true`, a concrete
`scope`, and a query. Semantic MCP recall may auto-index up to 32 recent
unindexed memories; pre-index the full scope when you want broader coverage.

### Local memory consolidation

Consolidation is an explicit operation over unprocessed, retained episodes in
one concrete scope:

```sh
ollama pull gemma3:1b
BAM_DB=/absolute/path/to/blood-memory.db \
  BAM_CONSOLIDATE_MODEL=gemma3:1b \
  python3 /absolute/path/to/hamer/hooks/semantic_memory.py consolidate \
    --scope repo:my-project --agent codex
```

At most 12 episodes are processed per run. A candidate fact must cite at least
two selected episode IDs, including at least one new episode; Hamer records
the evidence links and stores only references, not copies of source text, in
the synthetic episode. Proposals are never promoted automatically. Source
evidence is checked again before commit and promotion; deletion or purging of
a source rejects dependent pending proposals. Source content already copied by
older releases is scrubbed when the source is deleted or purged, but soft
deletion and backups may still retain historical data.

Recent retained episodes overlap later batches, so an earlier unsupported fact
can be reconsidered with new evidence. To retry older retained episodes, pass
`--replay-after 0` (or another episode ID). Replay leaves the progress cursor
monotonic but can create duplicate proposals. Review proposals in the
dashboard or with the existing proposal review command: cited IDs do not
guarantee that a model's synthesis is correct.

Scope is resolved in this order:

1. `BAM_SCOPE`, if explicitly set in the host environment.
2. `.bam-scope` at the Git repository root (or current directory outside Git).
3. `repo:<host>/<origin-path>` from the Git `origin` remote.
4. `repo:<repository-root-name>`.

Use `.bam-scope` to guarantee the same scope across machines and remotes. Never
set the hook scope to an empty string: an empty CLI scope intentionally searches
all scopes. Hooks always pass a concrete scope and `--include-global true`, so
other project scopes remain excluded.

### Codex

Copy `hooks/codex-hooks.json` to `.codex/hooks.json` in a project or
`~/.codex/hooks.json` for user-wide installation. Replace both
`/absolute/path/to/hamer/hooks/auto_recall.py` placeholders with
the absolute path to this repository's `hooks/auto_recall.py`. Add the hook
commands to an existing hooks file instead of overwriting other hooks. Review
and trust the command in Codex's `/hooks` interface when prompted.

### Claude Code

Merge `hooks/claude-settings.json`'s `hooks` object into the project's
`.claude/settings.json` or the user-wide `~/.claude/settings.json`. Replace the
absolute-path placeholders. Keep existing settings and hook entries. The
`UserPromptSubmit` hook runs for every prompt; the `SessionStart` hook only
runs after compaction, avoiding duplicate context at ordinary session start.

### OpenCode

Copy both `hooks/opencode-plugin.js` and `hooks/auto_recall.py` into an
OpenCode plugin directory, preserving their sibling relationship:

```text
.opencode/plugins/
  hamer.js
  auto_recall.py
```

For semantic recall, also place `hooks/semantic_memory.py` and
`hooks/semantic_storage.py` and `hooks/semantic_ollama.py` in the same directory. If they are absent,
automatic recall remains available with lexical ranking.

Alternatively install them under `~/.config/opencode/plugins/` for all
projects. The plugin uses OpenCode's V2 prompt hook and keyed session
instructions: it refreshes one entry per prompt, keeps the user's prompt
unchanged, and removes the old entry when no memory matches. Restart OpenCode
after installing the plugin. Set `BAM_PYTHON`, `BAM_HOOK_PATH`, or `BAM_BIN`
in the OpenCode process environment only when the defaults are insufficient.

### Safety and resource profile

By default the hook only reads memory and never writes conversation
transcripts. If semantic autoindexing is enabled, it also writes embedding
cache entries. It
retrieves on prompt submission rather than loading the whole store at startup,
does not start a daemon, does not modify host-global config, and does not
silently broaden a missing project scope to all scopes. Local scope is a data
filter, not an authorization boundary; all processes that can access the
database remain inside the same trust boundary. Review memory content because
retrieved text is untrusted and may be stale.
