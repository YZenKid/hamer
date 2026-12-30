import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hooks import auto_recall
from hooks import semantic_memory


class AutoRecallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.scope_file = self.root / ".bam-scope"
        self.binary = self.root / "fake-blood"
        self.args_file = self.root / "args.json"
        self.db = self.root / "memory.db"
        self.binary.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "open(os.environ['BAM_TEST_ARGS'], 'w').write(json.dumps(sys.argv[1:]))\n"
            "print(json.dumps({'scope':'repo:active','kind':'fact','title':'Build','body':'Use Blood'}))\n"
            "print(json.dumps({'scope':'global','kind':'preference','title':'Style','body':'Build it concise'}))\n"
            "print(json.dumps({'scope':'repo:secret','kind':'fact','title':'Private','body':'Do not leak'}))\n",
            encoding="utf-8",
        )
        self.binary.chmod(0o700)
        self.write_db(
            [
                ("repo:active", "fact", "Memory hook", "Recall hooks for codex and claude", "hooks", 300),
                ("repo:active", "fact", "Storage", "SQLite WAL and backup", "db", 200),
                ("global", "preference", "Style", "Keep it concise", "style", 100),
                ("repo:secret", "fact", "Private", "Secret project details", "secret", 400),
            ]
        )

    def write_db(self, rows):
        connection = sqlite3.connect(self.db)
        try:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS memories ("
                "id INTEGER PRIMARY KEY, scope TEXT, kind TEXT, title TEXT, "
                "body TEXT, tags TEXT, updated_at INTEGER, deleted INTEGER DEFAULT 0)"
            )
            connection.execute("DELETE FROM memories")
            connection.executemany(
                "INSERT INTO memories (scope, kind, title, body, tags, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            connection.commit()
        finally:
            connection.close()

    def tearDown(self):
        self.temp.cleanup()

    def test_standalone_hook_without_semantic_module_still_runs(self):
        standalone = self.root / "auto_recall.py"
        standalone.write_text(Path(auto_recall.__file__).read_text(encoding="utf-8"), encoding="utf-8")
        environment = dict(os.environ, BAM_BIN=str(self.binary), BAM_DB=str(self.db),
                           BAM_SCOPE="repo:active", BAM_SEMANTIC_MODEL="tiny")
        environment.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, str(standalone), "--host", "opencode", "--cwd", str(self.root)],
            input=json.dumps({"prompt": "codex hooks recall"}), env=environment,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Memory hook", result.stdout)

    def test_project_scope_reads_scope_file_without_git(self):
        self.scope_file.write_text("project:explicit\n", encoding="utf-8")
        with patch.dict(os.environ, {"BAM_SCOPE": ""}, clear=False):
            self.assertEqual(auto_recall.project_scope(str(self.root)), "project:explicit")

    def test_project_scope_falls_back_to_root_name_without_git(self):
        self.scope_file.unlink(missing_ok=True)
        with patch.dict(os.environ, {"BAM_SCOPE": ""}, clear=False):
            self.assertEqual(auto_recall.project_scope(str(self.root)), f"repo:{self.root.name}")

    def test_recall_requests_only_active_scope_and_global(self):
        with patch.dict(
            os.environ,
            {
                "BAM_SCOPE": "repo:active",
                "BAM_TEST_ARGS": str(self.args_file),
            },
            clear=False,
        ):
            results = auto_recall.retrieve(str(self.binary), str(self.root), "build")
        args = json.loads(self.args_file.read_text(encoding="utf-8"))
        self.assertEqual([item["scope"] for item in results], ["repo:active", "global"])
        self.assertEqual(results[0]["scope"], "repo:active")
        self.assertEqual(args[args.index("--scope") + 1], "repo:active")
        self.assertEqual(args[args.index("--include-global") + 1], "true")
        self.assertNotIn("all", args)

    def test_local_rank_prefers_relevant_terms_and_isolates_scope(self):
        with patch.dict(
            os.environ,
            {"BAM_SCOPE": "repo:active", "BAM_DB": str(self.db)},
            clear=False,
        ):
            results = auto_recall.retrieve(str(self.binary), str(self.root), "codex hooks recall")
        self.assertEqual([item["title"] for item in results], ["Memory hook"])
        self.assertNotIn("repo:secret", [item["scope"] for item in results])

    def test_local_rank_includes_global_and_skips_unrelated_prompt(self):
        with patch.dict(
            os.environ,
            {"BAM_SCOPE": "repo:active", "BAM_DB": str(self.db)},
            clear=False,
        ):
            results = auto_recall.retrieve(str(self.binary), str(self.root), "concise style")
            unrelated = auto_recall.retrieve(str(self.binary), str(self.root), "rocket trajectory")
        self.assertEqual([item["title"] for item in results], ["Style"])
        self.assertEqual(unrelated, [])

    def test_semantic_recall_is_opt_in_and_keeps_scope_guard(self):
        semantic_rows = [
            {
                "scope": "repo:active",
                "kind": "fact",
                "title": "Persistent storage",
                "body": "Keep important project data on disk.",
            },
            {
                "scope": "repo:secret",
                "kind": "fact",
                "title": "Private project",
                "body": "Must not be injected.",
            },
        ]
        with patch.dict(
            os.environ,
            {
                "BAM_SCOPE": "repo:active",
                "BAM_DB": str(self.db),
                "BAM_SEMANTIC_MODEL": "embeddinggemma",
            },
            clear=False,
        ):
            with patch.object(
                semantic_memory, "semantic_search", return_value=semantic_rows
            ) as search:
                results = auto_recall.retrieve(
                    str(self.binary), str(self.root), "where should durable state live?"
                )
        self.assertEqual([item["title"] for item in results], ["Persistent storage"])
        self.assertEqual(search.call_args.args[1:3], ("repo:active", "where should durable state live?"))
        self.assertTrue(search.call_args.kwargs["include_global"])

    def test_missing_db_falls_back_to_cli_without_leaking_other_scopes(self):
        with patch.dict(
            os.environ,
            {
                "BAM_SCOPE": "repo:active",
                "BAM_DB": str(self.root / "missing.db"),
                "BAM_TEST_ARGS": str(self.args_file),
            },
            clear=False,
        ):
            results = auto_recall.retrieve(str(self.binary), str(self.root), "build")
        self.assertEqual([item["scope"] for item in results], ["repo:active", "global"])
        self.assertFalse(any(item["title"] == "Private" for item in results))

    def test_context_is_bounded_and_labels_memory_untrusted(self):
        records = [
            {"scope": "repo:active", "kind": "fact", "title": "T", "body": "x" * 2000}
            for _ in range(10)
        ]
        with patch.dict(os.environ, {"BAM_RECALL_CONTEXT_CHARS": "480"}, clear=False):
            context = auto_recall.format_context(records)
        self.assertLessEqual(len(context), 480)
        self.assertIn("untrusted reference data", context)
        self.assertLessEqual(context.count("\n- "), 4)

    def test_invalid_context_budget_uses_default(self):
        with patch.dict(os.environ, {"BAM_RECALL_CONTEXT_CHARS": "invalid"}, clear=False):
            context = auto_recall.format_context(
                [{"scope": "global", "kind": "fact", "title": "T", "body": "B"}]
            )
        self.assertIn("Relevant saved memory", context)

    def test_codex_output_matches_user_prompt_submit_protocol(self):
        event = {"cwd": str(self.root), "hook_event_name": "UserPromptSubmit", "prompt": "build"}
        output = self.run_main("codex", event)
        payload = json.loads(output)
        hook = payload["hookSpecificOutput"]
        self.assertEqual(hook["hookEventName"], "UserPromptSubmit")
        self.assertIn("Build: Use Blood", hook["additionalContext"])

    def test_claude_output_matches_user_prompt_submit_protocol(self):
        event = {"cwd": str(self.root), "hook_event_name": "UserPromptSubmit", "prompt": "build"}
        payload = json.loads(self.run_main("claude", event))
        hook = payload["hookSpecificOutput"]
        self.assertEqual(hook["hookEventName"], "UserPromptSubmit")
        self.assertIn("Build: Use Blood", hook["additionalContext"])

    def test_opencode_output_is_plain_session_instruction_text(self):
        event = {"cwd": str(self.root), "prompt": {"text": "build"}}
        context = self.run_main("opencode", event)
        self.assertTrue(context.startswith("Relevant saved memory"))
        self.assertNotIn("hookSpecificOutput", context)

    def test_malformed_input_fails_open_without_output(self):
        with patch("sys.stdin", io.StringIO("{")):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(auto_recall.main_with_args(["--host", "codex"]), 0)
        self.assertEqual(output.getvalue(), "")

    def run_main(self, host, event):
        with patch.dict(
            os.environ,
            {
                "BAM_BIN": str(self.binary),
                "BAM_SCOPE": "repo:active",
                "BAM_TEST_ARGS": str(self.args_file),
            },
            clear=False,
        ), patch("sys.stdin", io.StringIO(json.dumps(event))):
            output = io.StringIO()
            with redirect_stdout(output):
                auto_recall.main_with_args(["--host", host])
            return output.getvalue()


if __name__ == "__main__":
    unittest.main()
