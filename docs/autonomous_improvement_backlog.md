# Autonomous Improvement Backlog

Starting queue for the re-runnable `/goal` passes (`GOAL.md`). Re-rank it from
current repo evidence before editing.

1. Extract `scripts/train.py`, by far the largest file, into cohesive modules
   under `src/arena_fighters/`. It owns checkpoint trust, replay analysis,
   artifact indexing, strategy reporting, long-run status, manifest generation,
   and CLI dispatch. Start with checkpoint trust, the security-sensitive
   boundary. Move behavior behind the existing tests before adding new APIs.
2. Cheap experiment diagnostics, so bad reward, map, or policy changes show up
   without real training: faster deterministic eval smoke presets, clearer
   promotion-audit summaries, stronger artifact schema tests.
3. A documented `pip-audit` command that runs from a fresh checkout (the lock
   file and CI exist; the audit step does not).
