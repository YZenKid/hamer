import json
import math
import os
import sqlite3
import time


def connect_database(path):
    previous_umask = os.umask(0o077)
    try:
        connection = sqlite3.connect(path, timeout=1.0)
    finally:
        os.umask(previous_umask)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 1000")
    return connection


def ensure_tables(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hamer_embeddings (
            memory_id INTEGER NOT NULL,
            revision INTEGER NOT NULL,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            vector_json TEXT NOT NULL,
            embedded_at INTEGER NOT NULL,
            PRIMARY KEY(memory_id, model)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_hamer_embeddings_model "
        "ON hamer_embeddings(model, memory_id)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hamer_consolidation_cursors (
            scope TEXT PRIMARY KEY,
            last_episode_id INTEGER NOT NULL,
            model TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS hamer_consolidation_evidence (
            proposal_id INTEGER NOT NULL,
            episode_id INTEGER NOT NULL,
            PRIMARY KEY(proposal_id, episode_id)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_consolidation_evidence_episode "
        "ON hamer_consolidation_evidence(episode_id, proposal_id)"
    )
    connection.commit()


def open_database(path):
    connection = connect_database(path)
    ensure_tables(connection)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return connection


def cached_vectors(connection, memories, model):
    ids = {memory["id"] for memory in memories}
    if not ids:
        return {}
    by_id = {}
    id_list = list(ids)
    for start in range(0, len(id_list), 500):
        batch = id_list[start:start + 500]
        placeholders = ",".join("?" for _ in batch)
        rows = connection.execute(
            "SELECT memory_id, revision, dimensions, vector_json "
            f"FROM hamer_embeddings WHERE model = ? AND memory_id IN ({placeholders})",
            (model, *batch),
        )
        by_id.update((row["memory_id"], row) for row in rows)
    vectors = {}
    for memory in memories:
        row = by_id.get(memory["id"])
        if row is None or row["revision"] != memory["revision"]:
            continue
        try:
            vector = json.loads(row["vector_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        if (isinstance(vector, list) and len(vector) == row["dimensions"]
                and all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)):
            vectors[memory["id"]] = vector
    return vectors


def store_vectors(connection, memories, vectors, model):
    now = int(time.time() * 1000)
    connection.executemany(
        """
        INSERT INTO hamer_embeddings(
            memory_id, revision, model, dimensions, vector_json, embedded_at
        ) VALUES(?, ?, ?, ?, ?, ?)
        ON CONFLICT(memory_id, model) DO UPDATE SET
            revision = excluded.revision,
            dimensions = excluded.dimensions,
            vector_json = excluded.vector_json,
            embedded_at = excluded.embedded_at
        """,
        [
            (memory["id"], memory["revision"], model, len(vector),
             json.dumps(vector, separators=(",", ":")), now)
            for memory, vector in zip(memories, vectors)
        ],
    )
