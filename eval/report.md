# Retrieval evaluation (T7)

Dataset: `eval/dataset.blood` (11 labelled memories, 7 queries across 2 scopes).
Metrics: Precision@10 (`relevant hits / 10`), Recall@10 (`relevant hits / expected`, macro-averaged only over queries with at least one relevant label), MRR over exact labelled key matches. Queries with no relevant labels report per-query Recall@10 as `0`; they remain in Precision@10 and MRR aggregates.
Toolchain: Blood 0.0.23, `hamer` 0.1.0-beta.1, schema version 3.

Run:

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood build -o /tmp/hamer
/tmp/hamer eval --out eval/baseline.json
/tmp/hamer eval --rank relevance --out eval/relevance.json
```

| Mode | Mean P@10 | Mean R@10 | Mean MRR |
| --- | ---: | ---: | ---: |
| baseline (`updated_at DESC, id DESC`) | 0.1000 | 1.0000 | 0.7857 |
| relevance (`kind` fact > decision, then recency) | 0.1000 | 1.0000 | 0.8571 |

The corpus is small, so exact Precision@10 is low by construction (fewer than
10 results are returned for every query); Recall@10 and MRR are the useful
ranking signals for this fixture. A larger corpus should accompany any
production ranking change.

`q-sqlite` deliberately changes rank order: baseline returns `sqlite-decoy` before
`sqlite-wal` (MRR 0.5); relevance mode returns `sqlite-wal` first (MRR 1.0).
`q-scope-leak` returns no rows from `repo:other`, and `q-other-scope` only sees
`foreign-wal`. The no-relevance scope check is excluded from aggregate recall
instead of being counted as a perfect-recall query. Repeating baseline
produces identical per-query rankings.
