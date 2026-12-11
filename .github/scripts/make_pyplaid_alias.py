"""Generate the ``pyplaid`` transitional alias package.

PLAID is published on PyPI as ``plaid``. During the transition, ``pyplaid`` is
published as an empty distribution that only depends on ``plaid`` at the same
version: existing ``pip install pyplaid`` keeps working, and the ``plaid``
module is owned by a single distribution (two distributions shipping the same
files break the environment when either one is uninstalled).

Usage::

    python .github/scripts/make_pyplaid_alias.py <version> <output-dir>
    uv build <output-dir> --wheel --sdist --out-dir dist-pyplaid

Python version bounds and extras are read from the root ``pyproject.toml`` so
the alias cannot drift from ``plaid``.

TODO: remove once the transition to ``plaid`` is over.
"""

import argparse
import json
import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

README = """# pyplaid

PLAID is now published on PyPI as [`plaid`](https://pypi.org/project/plaid/).

`pyplaid` is a transitional alias: it contains no code and only installs
`plaid=={version}`. Replace `pyplaid` with `plaid` in your requirements.

## Upgrading from `pyplaid` < 1.1

Older `pyplaid` releases contain the `plaid` module itself. Upgrading such an
install in place with pip removes the module
(`ModuleNotFoundError: No module named 'plaid'`). Uninstall it first:

```bash
pip uninstall pyplaid
pip install plaid
```

or repair an environment where this already happened with:

```bash
pip install --force-reinstall --no-deps plaid
```
"""


def _toml_str(value: str) -> str:
    # JSON string escaping is valid TOML basic-string escaping.
    return json.dumps(value)


def render_pyproject(version: str, root_pyproject: dict) -> str:
    """Return the ``pyproject.toml`` of the ``pyplaid`` alias for ``version``."""
    project = root_pyproject["project"]
    extras = sorted(project.get("optional-dependencies", {}))
    authors = ", ".join(
        "{" + ", ".join(f"{key} = {_toml_str(value)}" for key, value in a.items()) + "}"
        for a in project["authors"]
    )
    lines = [
        "[build-system]",
        # setuptools>=77 for PEP 639 ``license`` / ``license-files`` support.
        'requires = ["setuptools>=77"]',
        'build-backend = "setuptools.build_meta"',
        "",
        "[project]",
        'name = "pyplaid"',
        f"version = {_toml_str(version)}",
        f"description = {_toml_str('Transitional alias of plaid: install plaid instead.')}",
        'readme = {file = "README.md", content-type = "text/markdown"}',
        f"requires-python = {_toml_str(project['requires-python'])}",
        f"authors = [{authors}]",
        'license = "BSD-3-Clause"',
        'license-files = ["LICENSE.txt"]',
        f"dependencies = [{_toml_str(f'plaid=={version}')}]",
        "",
        "[project.optional-dependencies]",
        *(f"{extra} = [{_toml_str(f'plaid[{extra}]=={version}')}]" for extra in extras),
        "",
        "[project.urls]",
        *(f"{key} = {_toml_str(url)}" for key, url in project.get("urls", {}).items()),
        "",
        "[tool.setuptools]",
        "packages = []",
        "",
    ]
    return "\n".join(lines)


def write_alias(version: str, out_dir: Path) -> Path:
    """Write the alias project (pyproject, README, LICENSE) into ``out_dir``."""
    root_pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pyproject.toml").write_text(render_pyproject(version, root_pyproject))
    (out_dir / "README.md").write_text(README.format(version=version))
    shutil.copyfile(ROOT / "LICENSE.txt", out_dir / "LICENSE.txt")
    return out_dir


def main() -> None:
    """Command-line entry point: write the alias project and print its directory."""
    parser = argparse.ArgumentParser(
        description="Generate the pyplaid transitional alias package."
    )
    parser.add_argument("version", help="plaid version the alias pins, e.g. 1.1.0")
    parser.add_argument(
        "out_dir", type=Path, help="directory to write the alias project into"
    )
    args = parser.parse_args()
    print(write_alias(args.version, args.out_dir))


if __name__ == "__main__":
    main()
