"""PreToolUse hook: block hand edits to generated outputs and caches.

results/, figures/ and data/ are produced by the pipeline (CLAUDE.md: "never edit by hand").
Exit code 2 blocks the tool call and shows stderr to the model.
"""
import json
import sys
from pathlib import PurePath

PROTECTED = ("results", "figures", "data")

event = json.load(sys.stdin)
path = event.get("tool_input", {}).get("file_path") or event.get("tool_input", {}).get("notebook_path")
if not path:
    sys.exit(0)

root = PurePath(event.get("cwd", "."))
p = PurePath(path)
try:
    parts = p.relative_to(root).parts if p.is_absolute() else p.parts
except ValueError:
    sys.exit(0)  # outside the repo (e.g. scratchpad): allowed

if parts and parts[0] in PROTECTED:
    print(f"Blocked: {path} is generated. Regenerate it with run_backtest.py / "
          "generate_tables.py / generate_figures.py instead of editing it.", file=sys.stderr)
    sys.exit(2)
