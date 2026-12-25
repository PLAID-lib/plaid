"""Importing plaid must not configure the application's logging."""

import subprocess
import sys

_SCRIPT = """
import logging
root = logging.getLogger()
before = (list(root.handlers), root.level)
import plaid
for name in plaid.storage.registry.available_backends():
    plaid.storage.get_backend(name)
after = (list(root.handlers), root.level)
assert after == before, (before, after)
"""


def test_import_plaid_leaves_root_logger_unchanged():
    """Libraries must leave root logger handlers and level to the application."""
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
