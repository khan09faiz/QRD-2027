# Coding-assistant setup

How the repo is configured for AI-assisted development, and why. Everything lives in `CLAUDE.md`
and `.claude/`. Personal overrides go in `CLAUDE.local.md` and `.claude/settings.local.json`,
which are not tracked.

## Layers

| Layer | File(s) | Loaded | Purpose |
|---|---|---|---|
| Project memory | `CLAUDE.md` | Every session | Short routing table: module map, core maths, rules |
| Docs | `docs/*.md` | On demand | Detail that would bloat `CLAUDE.md` |
| Slash commands | `.claude/commands/*.md` | When invoked | Repeatable workflows |
| Subagents | `.claude/agents/*.md` | When delegated | Focused reviews in a separate context window |
| Hooks | `.claude/settings.json` → `.claude/hooks/` | Automatically | Rules enforced in code, not by request |
| Permissions | `.claude/settings.json` | Automatically | Allow safe commands, deny reading big data files |

## Slash commands

| Command | Does |
|---|---|
| `/plan <task>` | Writes a plan (goal, checks, files, tests, cache impact) and waits for approval |
| `/check` | Runs pytest and checks that changed code has matching tests |
| `/backtest-quick [B]` | Smoke-runs the full pipeline with a small bootstrap into `data/quick/` |
| `/review` | Runs tests, then `quant-reviewer` (plus `paper-consistency` if gate code changed) |
| `/new-strategy <name>` | Adds a weighting rule end to end, following the research protocol |
| `/paper-sync [section]` | Checks paper drafts against code and results |

## Subagents

| Agent | Model | Use for |
|---|---|---|
| `quant-reviewer` | sonnet | Look-ahead, weight invariants, gate maths, constants, caches, test coverage |
| `paper-consistency` | sonnet | Formulas, parameters and quoted numbers in `paper/` vs code and results |
| `lit-scout` | sonnet | Focused literature search and prior-art checks |

Subagents read files in their own context and return only a short report, which keeps the main
conversation small. They review; they don't edit. Delegate only when a task needs many file reads
or an independent second look. Otherwise working directly is cheaper.

## Hooks

- `PreToolUse` → `protect_paths.py` blocks Edit and Write into `results/`, `figures/` and `data/`.
  Those are generated. Regenerate them instead.

Not added on purpose: running pytest after every edit (15 s each time adds up), and auto-formatting
(it would rewrite untouched code and break the smallest-diff rule).

## MCP servers

None are configured. `gh` covers GitHub, and `data_loader.py` is the only place allowed to touch the
network. Add one only for a concrete need, and document it here. Possible future candidates: a GitHub
MCP for PR review comments, or a document connector for the paper.

## Token and context rules

- Keep `CLAUDE.md` under ~150 lines. It is loaded every session, so detail belongs in `docs/`.
- Grep for symbols instead of reading whole files, and inspect DataFrames with `.shape`, `.head()` or `describe()`.
- `data/*.parquet` and `results/*.csv` are denied for direct reading. Query them with pandas.
- Long runs go in the background with output written to a file. Read it with `grep`, never in full
  (the optimiser emits thousands of warning lines).
- Use `/clear` between unrelated tasks. Use `/compact` when a long task is half done.
- Use plan mode or `/plan` for anything over ~3 files. A wrong plan costs less than a wrong diff.

## Sources these ideas came from

- Karpathy-inspired coding guidelines (`forrestchang/andrej-karpathy-skills`): think first, simplicity,
  surgical changes, goal-driven loops.
- `obra/superpowers`: brainstorm → write-plan → execute-plan, with verification gates.
- `pedrohcgs/claude-code-my-workflow`: academic research template with multi-agent review and
  replication protocols.
- `VoltAgent/awesome-claude-code-subagents`, `disler/claude-code-hooks-mastery`,
  `shanraisshan/claude-code-best-practice`: subagent and hook patterns.
- Anthropic's Claude Code best practices: lean CLAUDE.md, `/clear`, plan mode, subagents for context isolation.
