"""Run pyright and fail unless its errors match the committed baseline.

Run it from an environment synced with ``uv.lock``, as in the lint workflow::

    uv run python .github/scripts/check_types.py [--update]

``--update`` lowers the baseline after errors were fixed. It never raises it.
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

PYRIGHT = "pyright@1.1.414"
ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("pyright_baseline.json")


def main() -> int:
    """Compare the number of errors per file and rule with the baseline."""
    command = ["uvx", PYRIGHT, "--pythonpath", sys.executable, "--outputjson"]
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if result.returncode not in (0, 1):  # 1: errors were found
        print(result.stdout)
        return result.returncode
    errors = {}
    for item in json.loads(result.stdout)["generalDiagnostics"]:
        if item["severity"] == "error":
            path = Path(item["file"]).relative_to(ROOT).as_posix()
            line = item["range"]["start"]["line"] + 1
            errors.setdefault(f"{path}:{item.get('rule', 'syntax')}", []).append(
                f"{path}:{line}: {item['message']}"
            )

    # shortcut: an error replaced by another one of the same rule in the same file is
    # not seen. Store the messages too if that happens.
    counts = Counter({key: len(messages) for key, messages in errors.items()})
    baseline = Counter(json.loads(BASELINE.read_text()))
    new, fixed = counts - baseline, baseline - counts
    for key in sorted(new):
        print(f"{new[key]} new error(s) among these {counts[key]} of {key}:")
        print("\n".join(errors[key]))
    if fixed and "--update" in sys.argv:
        BASELINE.write_text(
            json.dumps(counts & baseline, indent=2, sort_keys=True) + "\n"
        )
    elif fixed:
        print(f"Errors were fixed, lower the baseline with --update: {dict(fixed)}")
        return 1
    print(f"{counts.total()} errors, {new.total()} new")
    return 1 if new else 0


if __name__ == "__main__":
    raise SystemExit(main())
