import json
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hooks import semantic_memory


class SemanticMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        connection = semantic_memory.open_database(self.db_path)
        connection.executescript(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY,
                scope TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                tags TEXT NOT NULL,
                agent TEXT NOT NULL,
                source TEXT NOT NULL,
                revision INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                deleted INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                source TEXT NOT NULL,
                agent TEXT NOT NULL,
                provider TEXT NOT NULL,
                content TEXT NOT NULL,
                retention_until INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                deleted INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER NOT NULL,
                scope TEXT NOT NULL,
                proposal_type TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                tags TEXT NOT NULL,
                from_title TEXT NOT NULL,
                to_title TEXT NOT NULL,
                label TEXT NOT NULL,
                status TEXT NOT NULL,
                agent TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                reviewed_at INTEGER NOT NULL DEFAULT 0,
                promoted_memory_id INTEGER NOT NULL DEFAULT 0,
                promoted_relation_id INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self.connection = connection

    def tearDown(self):
        self.connection.close()
        self.tempdir.cleanup()

    def insert_memory(self, memory_id, scope, title, body, updated_at=10, revision=1):
        self.connection.execute(
            """
            INSERT INTO memories(
                id, scope, kind, title, body, tags, agent, source, revision,
                created_at, updated_at, deleted
            ) VALUES(?, ?, 'fact', ?, ?, '', 'codex', 'test', ?, 1, ?, 0)
            """,
            (memory_id, scope, title, body, revision, updated_at),
        )
        self.connection.commit()

    def insert_episode(self, source, content, created_at=10):
        cursor = self.connection.execute(
            """
            INSERT INTO episodes(
                scope, source, agent, provider, content, retention_until, created_at, deleted
            ) VALUES('repo:test', ?, 'codex', 'fixture', ?, 9999999999999, ?, 0)
            """,
            (source, content, created_at),
        )
        self.connection.commit()
        return cursor.lastrowid

    def test_rejects_non_loopback_ollama_endpoint(self):
        with patch.dict(
            "os.environ",
            {"BAM_OLLAMA_URL": "http://example.com:11434"},
            clear=False,
        ):
            with self.assertRaisesRegex(ValueError, "loopback"):
                semantic_memory.base_url_from_env()

    def test_rejects_malformed_ollama_responses(self):
        class FakeResponse:
            status = 200

            def __init__(self, body):
                self.body = body

            def read(self, _limit):
                return self.body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with patch("urllib.request.urlopen", return_value=FakeResponse(b"[]")):
            with self.assertRaisesRegex(ValueError, "non-object"):
                semantic_memory.embed_texts(["hello"], "tiny")
        with patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(b'{"embeddings": [[1, "bad"]]}'),
        ):
            with self.assertRaisesRegex(ValueError, "non-numeric"):
                semantic_memory.embed_texts(["hello"], "tiny")

    def test_consolidation_redacts_private_spans_and_secret_lines(self):
        content = (
            "Public project decision\n"
            "api_key=do-not-send\n"
            "<private>private note</private>\n"
            "Public follow-up"
        )
        redacted = semantic_memory._redact_content(content)
        self.assertIn("Public project decision", redacted)
        self.assertIn("Public follow-up", redacted)
        self.assertNotIn("do-not-send", redacted)
        self.assertNotIn("private note", redacted)

    def test_semantic_search_uses_cached_embeddings_and_scope_filter(self):
        self.insert_memory(1, "repo:test", "Configure the database", "SQLite setup")
        self.insert_memory(2, "repo:test", "UI colors", "Use a blue palette", updated_at=9)
        self.insert_memory(3, "repo:other", "Database credentials", "Do not leak this")
        self.insert_memory(4, "global", "Database preference", "Use local storage", updated_at=8)

        def fake_embed(texts, model, base_url=None, timeout=None):
            return [[1.0, 0.0] if "database" in text.lower() or text == "persist data" else [0.0, 1.0] for text in texts]

        with patch.object(semantic_memory, "embed_texts", side_effect=fake_embed):
            indexed = semantic_memory.index_memories(
                self.connection, "repo:test", include_global=True, model="tiny"
            )
            results = semantic_memory.semantic_search(
                self.db_path,
                "repo:test",
                "persist data",
                include_global=True,
                model="tiny",
                limit=5,
            )

        self.assertEqual(indexed["indexed"], 3)
        self.assertEqual([item["id"] for item in results], [1, 4])
        self.assertNotIn(3, [item["id"] for item in results])

    def test_revision_change_invalidates_cached_embedding(self):
        self.insert_memory(1, "repo:test", "Old title", "old body")
        with patch.object(semantic_memory, "embed_texts", return_value=[[1.0, 0.0]]) as embed:
            semantic_memory.index_memories(self.connection, "repo:test", model="tiny")
            self.connection.execute(
                "UPDATE memories SET title = ?, revision = 2 WHERE id = 1",
                ("New title",),
            )
            self.connection.commit()
            results = semantic_memory.semantic_search(
                self.db_path,
                "repo:test",
                "new idea",
                model="tiny",
                autoindex_limit=1,
            )

        self.assertEqual(embed.call_count, 3)
        self.assertEqual(results[0]["title"], "New title")
        row = self.connection.execute(
            "SELECT revision FROM hamer_embeddings WHERE memory_id = 1 AND model = 'tiny'"
        ).fetchone()
        self.assertEqual(row[0], 2)

    def test_semantic_search_does_not_create_tables_without_autoindex(self):
        self.connection.execute("DROP TABLE hamer_embeddings")
        self.connection.commit()
        self.insert_memory(1, "repo:test", "No cache yet", "Nothing embedded")
        with patch.object(semantic_memory, "embed_texts") as embed:
            results = semantic_memory.semantic_search(
                self.db_path, "repo:test", "anything", model="tiny"
            )
        self.assertEqual(results, [])
        embed.assert_not_called()
        row = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'hamer_embeddings'"
        ).fetchone()
        self.assertIsNone(row)

    def test_unindexed_lexical_match_is_not_hidden_by_cached_memory(self):
        self.insert_memory(1, "repo:test", "Old cached", "Unrelated")
        self.insert_memory(2, "repo:test", "Exact matching target", "exact matching target")
        self.connection.execute(
            "INSERT INTO hamer_embeddings VALUES (1, 1, 'tiny', 2, '[1,0]', 0)"
        )
        self.connection.commit()
        with patch.object(semantic_memory, "embed_texts", return_value=[[1.0, 0.0]]):
            results = semantic_memory.semantic_search(
                self.db_path, "repo:test", "exact matching target", model="tiny"
            )
        self.assertEqual(results[0]["id"], 2)
        self.assertIsNone(results[0]["cosine_similarity"])

    def test_search_and_index_cover_memories_beyond_first_page(self):
        self.connection.executemany(
            "INSERT INTO memories VALUES (?, 'repo:test', 'fact', ?, ?, '', "
            "'codex', 'test', 1, 1, ?, 0)",
            [(item, f"title {item}", "archive match" if item == 1 else "other", item)
             for item in range(1, 2003)],
        )
        self.connection.commit()
        results = semantic_memory.semantic_search(
            self.db_path, "repo:test", "archive match", model="tiny"
        )
        self.assertEqual([item["id"] for item in results], [1])
        with patch.object(semantic_memory, "embed_texts", return_value=[[1.0, 0.0]]):
            result = semantic_memory.index_memories(
                self.connection, "repo:test", model="tiny", limit=1, offset=2001
            )
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(
            self.connection.execute("SELECT memory_id FROM hamer_embeddings").fetchone()[0], 1
        )

    def test_default_database_path_and_clean_missing_database_error(self):
        with patch.dict(os.environ, {"BAM_DB": ""}, clear=False):
            self.assertEqual(semantic_memory.db_path_from_env(), Path("blood-memory.db").resolve())
        environment = dict(os.environ, BAM_DB=str(self.db_path.parent / "missing.db"))
        result = subprocess.run(
            [sys.executable, str(Path(semantic_memory.__file__)), "search",
             "--scope", "repo:test", "--query", "query"],
            env=environment, capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("database does not exist", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_consolidation_stages_only_evidence_backed_pending_proposals(self):
        first = self.insert_episode("session:1", "decided database stays local")
        second = self.insert_episode("session:2", "confirmed data remains on local SQLite")
        third = self.insert_episode("session:3", "unrelated later episode")
        with patch.object(
            semantic_memory,
            "_chat_consolidation",
            return_value=[
                {
                    "title": "Keep memory local",
                    "body": "Hamer stores project memory in local SQLite.",
                    "evidence_ids": [first, second],
                },
                {
                    "title": "Unsupported claim",
                    "body": "A claim without matching sources.",
                    "evidence_ids": [999999, third],
                },
            ],
        ):
            result = semantic_memory.consolidate(
                self.db_path, "repo:test", "codex", model="tiny"
            )
            repeated = semantic_memory.consolidate(
                self.db_path, "repo:test", "codex", model="tiny"
            )

        proposal = self.connection.execute(
            "SELECT title, body, status, source FROM proposals"
        ).fetchone()
        self.assertEqual(result["proposals"], 1)
        self.assertEqual(repeated["status"], "needs-two-new-episodes")
        self.assertEqual(proposal["title"], "Keep memory local")
        self.assertEqual(proposal["status"], "pending")
        self.assertIn(f"{first},{second}", proposal["source"])

    def test_consolidation_rejects_private_or_secret_output(self):
        first = self.insert_episode("session:1", "regular project detail")
        second = self.insert_episode("session:2", "the same project detail")
        with patch.object(
            semantic_memory,
            "_chat_consolidation",
            return_value=[
                {
                    "title": "API key leaked",
                    "body": "This text includes an api_key value.",
                    "evidence_ids": [first, second],
                }
            ],
        ):
            result = semantic_memory.consolidate(
                self.db_path, "repo:test", "codex", model="tiny"
            )
        self.assertEqual(result["proposals"], 0)
        self.assertEqual(result["status"], "no-supported-facts")

    def test_consolidation_rejects_private_tags_and_non_string_output(self):
        first = self.insert_episode("session:1", "regular detail")
        second = self.insert_episode("session:2", "same regular detail")
        facts = [
            {"title": "Leaked", "body": "<private>hidden text</private>", "evidence_ids": [first, second]},
            {"title": ["not", "a", "title"], "body": "A valid length body", "evidence_ids": [first, second]},
        ]
        with patch.object(semantic_memory, "_chat_consolidation", return_value=facts):
            result = semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        self.assertEqual(result["proposals"], 0)

    def test_consolidation_rechecks_deleted_evidence_before_commit(self):
        first = self.insert_episode("one", "First evidence")
        second = self.insert_episode("two", "Second evidence")

        def delete_during_request(*_args):
            self.connection.execute("UPDATE episodes SET deleted = 1 WHERE id = ?", (first,))
            self.connection.commit()
            return [{"title": "Fact", "body": "A supported fact", "evidence_ids": [first, second]}]

        with patch.object(semantic_memory, "_chat_consolidation", side_effect=delete_during_request):
            result = semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        self.assertEqual(result["status"], "evidence-changed")
        self.assertEqual(self.connection.execute("SELECT count(*) FROM proposals").fetchone()[0], 0)
        self.assertEqual(self.connection.execute(
            "SELECT count(*) FROM hamer_consolidation_cursors"
        ).fetchone()[0], 0)

    def test_consolidation_guards_empty_result_against_concurrent_cursor(self):
        self.insert_episode("one", "First evidence")
        self.insert_episode("two", "Second evidence")

        def concurrent_update(*_args):
            self.connection.execute(
                "INSERT INTO hamer_consolidation_cursors VALUES ('repo:test', 999, 'other', 1)"
            )
            self.connection.commit()
            return []

        with patch.object(semantic_memory, "_chat_consolidation", side_effect=concurrent_update):
            result = semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        self.assertEqual(result["status"], "concurrent-run-skipped")
        self.assertEqual(self.connection.execute(
            "SELECT last_episode_id FROM hamer_consolidation_cursors"
        ).fetchone()[0], 999)

    def test_no_facts_can_be_reconsidered_with_later_evidence(self):
        first = self.insert_episode("one", "First evidence")
        self.insert_episode("two", "Second evidence")
        with patch.object(semantic_memory, "_chat_consolidation", return_value=[]):
            self.assertEqual(semantic_memory.consolidate(
                self.db_path, "repo:test", "codex", model="tiny"
            )["status"], "no-supported-facts")
        third = self.insert_episode("three", "Later evidence")
        facts = [{"title": "Fact", "body": "A supported fact", "evidence_ids": [first, third]}]
        with patch.object(semantic_memory, "_chat_consolidation", return_value=facts):
            result = semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        self.assertEqual(result["proposals"], 1)
        evidence = self.connection.execute(
            "SELECT episode_id FROM hamer_consolidation_evidence ORDER BY episode_id"
        ).fetchall()
        self.assertEqual([row[0] for row in evidence], [first, third])

    def test_explicit_replay_preserves_cursor_and_can_recover_old_evidence(self):
        first = self.insert_episode("one", "First evidence")
        second = self.insert_episode("two", "Second evidence")
        with patch.object(semantic_memory, "_chat_consolidation", return_value=[]):
            semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        self.connection.execute(
            "UPDATE hamer_consolidation_cursors SET last_episode_id = 100 WHERE scope = 'repo:test'"
        )
        self.connection.commit()
        facts = [{"title": "Fact", "body": "A supported fact", "evidence_ids": [first, second]}]
        with patch.object(semantic_memory, "_chat_consolidation", return_value=facts):
            result = semantic_memory.consolidate(
                self.db_path, "repo:test", "codex", model="tiny", replay_after=0
            )
        self.assertEqual(result["proposals"], 1)
        self.assertEqual(self.connection.execute(
            "SELECT last_episode_id FROM hamer_consolidation_cursors"
        ).fetchone()[0], 100)

    def test_synthetic_episode_has_no_source_copy_and_earliest_retention(self):
        first = self.insert_episode("one", "Private source body")
        second = self.insert_episode("two", "Second source body")
        expiry = int(time.time() * 1000) + 60_000
        self.connection.execute(
            "UPDATE episodes SET retention_until = ? WHERE id = ?", (expiry, first)
        )
        self.connection.commit()
        facts = [{"title": "Fact", "body": "A supported fact", "evidence_ids": [first, second]}]
        with patch.object(semantic_memory, "_chat_consolidation", return_value=facts):
            semantic_memory.consolidate(self.db_path, "repo:test", "codex", model="tiny")
        synthetic = self.connection.execute(
            "SELECT content, retention_until FROM episodes WHERE source LIKE 'consolidation:%'"
        ).fetchone()
        self.assertNotIn("Private source body", synthetic["content"])
        self.assertEqual(synthetic["retention_until"], expiry)

    def test_mcp_search_serializes_complete_memory_fields_and_scope(self):
        self.insert_memory(1, "repo:test", "Local database", "SQLite stores state")
        self.insert_memory(2, "repo:other", "Other project", "SQLite stores state")
        request = {
            "scope": "repo:test",
            "query": "where is state stored",
            "include_global": True,
            "limit": 5,
        }
        with patch.dict("os.environ", {"BAM_DB": str(self.db_path)}, clear=False):
            with patch.object(
                semantic_memory, "embed_texts", return_value=[[1.0, 0.0]]
            ):
                with patch("sys.stdin", io.StringIO(json.dumps(request))):
                    with patch("sys.stdout", io.StringIO()) as output:
                        semantic_memory.mcp_search()
        payload = json.loads(output.getvalue())
        self.assertEqual([item["id"] for item in payload["memories"]], [1])
        memory = payload["memories"][0]
        self.assertIs(memory["deleted"], False)
        for field in ("scope", "kind", "title", "body", "tags", "agent", "source"):
            self.assertIn(field, memory)


if __name__ == "__main__":
    unittest.main()
