"""Tests for the transitional ``pyplaid`` alias package generator."""

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "make_pyplaid_alias.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_pyplaid_alias", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_alias_pins_plaid_and_mirrors_root_metadata(tmp_path):
    generator = _load_generator()
    root = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]

    out_dir = generator.write_alias("1.2.3", tmp_path / "alias")
    alias = tomllib.loads((out_dir / "pyproject.toml").read_text())["project"]

    assert alias["name"] == "pyplaid"
    assert alias["version"] == "1.2.3"
    assert alias["dependencies"] == ["plaid==1.2.3"]
    assert alias["requires-python"] == root["requires-python"]
    assert alias["optional-dependencies"] == {
        extra: [f"plaid[{extra}]==1.2.3"]
        for extra in root.get("optional-dependencies", {})
    }
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "LICENSE.txt").is_file()


def test_alias_mirrors_all_authors():
    generator = _load_generator()
    root = {
        "project": {
            "requires-python": ">=3.11",
            "authors": [
                {"name": "Safran", "email": "a@example.com"},
                {"name": 'Jane "J" Doe'},
            ],
        }
    }

    alias = tomllib.loads(generator.render_pyproject("1.2.3", root))["project"]

    assert alias["authors"] == root["project"]["authors"]
    assert alias["license"] == "BSD-3-Clause"
    assert alias["license-files"] == ["LICENSE.txt"]


def test_alias_readme_documents_upgrade_from_full_copy(tmp_path):
    generator = _load_generator()
    out_dir = generator.write_alias("1.2.3", tmp_path / "alias")
    readme = (out_dir / "README.md").read_text()

    assert "plaid==1.2.3" in readme
    assert "pip uninstall pyplaid" in readme
    assert "pip install --force-reinstall --no-deps plaid" in readme


def test_alias_ships_no_code(tmp_path):
    generator = _load_generator()
    out_dir = generator.write_alias("1.2.3", tmp_path / "alias")
    config = tomllib.loads((out_dir / "pyproject.toml").read_text())

    assert config["tool"]["setuptools"]["packages"] == []
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "LICENSE.txt",
        "README.md",
        "pyproject.toml",
    ]
