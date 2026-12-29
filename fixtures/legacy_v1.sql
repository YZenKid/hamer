CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    agent TEXT NOT NULL,
    source TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE memory_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    tags TEXT NOT NULL,
    agent TEXT NOT NULL,
    source TEXT NOT NULL,
    changed_at INTEGER NOT NULL,
    action TEXT NOT NULL,
    UNIQUE(memory_id, revision)
);
CREATE TABLE relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id INTEGER NOT NULL,
    to_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    scope TEXT NOT NULL,
    agent TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE(from_id, to_id, label)
);
INSERT INTO memories(scope,kind,title,body,tags,agent,source,revision,created_at,updated_at,deleted)
VALUES('repo:legacy','fact','Legacy fact','survives upgrade','','codex','legacy:1',1,100,100,0);
INSERT INTO memory_revisions(memory_id,revision,title,body,tags,agent,source,changed_at,action)
VALUES(1,1,'Legacy fact','survives upgrade','','codex','legacy:1',100,'create');
