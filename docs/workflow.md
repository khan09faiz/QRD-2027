# Development workflow

Every task follows one loop. Small tasks go through it in minutes, so don't skip steps.

```
explore → plan → implement → verify → review → PR
```

1. **Explore.** Start from the module map and [architecture.md](architecture.md). Grep for symbols
   instead of reading whole files. Look at DataFrames with `.shape`, `.head()` or summary statistics only.
2. **Plan.** State the goal, what "done" means as a check, the files to touch, the tests, and the cache
   impact. With the assistant, use `/plan <task>` or plan mode. Ask about anything that touches the maths.
3. **Implement.** Make the smallest diff that solves the task. No drive-by refactors or reformatting.
   New constants go in `config.py`.
4. **Verify.** Run `python -m pytest -q` (`/check`). For pipeline changes, run `/backtest-quick`
   (about 2–3 minutes, writes only to `data/quick/`), then the full run in the background.
5. **Review.** Run `/review`, which runs tests, the `quant-reviewer` agent, and `paper-consistency` when gate code changed.
6. **PR.** Branch `feature/<topic>` or `fix/<topic>` from `main`. Use an imperative commit subject and a body
   explaining *why*. Commit regenerated results separately. The PR goes to Shivangi with open questions listed.

## Branches and commits

- Never push to `main`.
- One logical change per commit. Keep code changes and regenerated outputs in separate commits.
- PR body: what changed, why, how it was verified (tests, smoke run, full run), numbers that moved,
  and open questions.

## Long or slow work

- The full run downloads data the first time and builds caches. Run it in the background and log to a file.
- Delete a cache only when its inputs change. Prefer bumping `CACHE_VERSION`.
