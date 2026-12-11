"""Hook to check that uv.lock only references public package indexes.

A user-level uv configuration (e.g. ``~/.config/uv/uv.toml``) pointing to a
private mirror rewrites every URL of ``uv.lock`` on ``uv lock``. Such a lock
file cannot be used by the CI runners, so it must not be committed.
"""

import argparse
import re
from collections.abc import Sequence
from typing import Union

# Hosts that uv.lock is allowed to reference.
ALLOWED_HOSTS = {"pypi.org", "files.pythonhosted.org"}

URL_PATTERN = re.compile(r"https?://([^/\"'\s:]+)")

FIX_COMMAND = "uv lock --no-config --default-index https://pypi.org/simple"


def main(argv: Union[Sequence[str], None] = None) -> int:
    """Function to check the hosts referenced in uv.lock files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("filenames", nargs="*", help="Filenames to check")
    args = parser.parse_args(argv)

    violations = []
    for filename in args.filenames:
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            for lineno, line in enumerate(f, 1):
                for host in URL_PATTERN.findall(line):
                    if host.lower() not in ALLOWED_HOSTS:
                        violations.append((filename, lineno, host))

    if violations:
        hosts = sorted({host for _, _, host in violations})
        print(
            f"Found {len(violations)} reference(s) to non-public package "
            f"index host(s): {', '.join(hosts)}"
        )
        for filename, lineno, host in violations[:10]:
            print(f"  {filename}:{lineno}: {host}")
        if len(violations) > 10:
            print(f"  ... and {len(violations) - 10} more")
        print("--")
        print(f"Allowed hosts: {', '.join(sorted(ALLOWED_HOSTS))}")
        print("Regenerate the lock file against the public PyPI index with:")
        print(f"  git checkout -- uv.lock && {FIX_COMMAND}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
