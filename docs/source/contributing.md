# Contributing

## 1. Contributor License Agreement (CLA)

When you make your first contribution to this project, you will be automatically prompted to sign our Contributor License Agreement (CLA) through GitHub. This is a one-time process that you'll need to complete before your contributions can be accepted.

By signing the CLA, you agree to:

- Grant perpetual, worldwide, non-exclusive licenses for copyright and patent
- Represent that you have the rights to contribute, originality, and will disclose third-party restrictions
- Provide contributions "AS IS" without warranties

The agreement will be presented automatically through GitHub's interface when you make your first pull request.

## 2. How to contribute

### 2.1. Coding Standards
- Follow PEP 8 and PEP 257 guidelines
- Use snake_case naming convention
- Prefer one class per file
- Aim for simple and flexible API design
- Maintain 100% test coverage

### 2.2. Contributing Process
- Write local/unit tests for your changes
- Include examples when adding new features
- Submit a pull request with your changes

### 2.3. Issue Guidelines
When reporting issues:
- Provide clear reproduction steps
- Describe expected behavior
- Include PLAID version information
- Attach relevant logs

For feature requests:
- Describe the feature in detail
- Explain the use cases
- Provide examples if possible

## 3. Development setup

### 3.1. Prerequisites

- Git
- Python (`>=3.11, <3.15`)
- Conda or uv package manager

### 3.2. Installation Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/PLAID-lib/plaid.git
   ```
2. Configure the development environment:

    - Using conda (Windows, macOS and Linux):

      ```bash
      conda env create -n plaid-dev -f environment.yml
      conda activate plaid-dev
      pip install -e . --no-deps
      ```

    - Using uv (Linux):

      ```bash
      uv sync --dev --extra viewer
      ```

## 4. Tests and examples

To check the installation, you can run the unit test suite:

```bash
uv run pytest tests             # one process per core
uv run pytest tests --cov=src   # same, with the coverage
uv run pytest tests -n 0        # one process, for a debugger or a single test
```

To test further and learn about simple use cases, you can run and explore the examples:

```bash
cd examples
uv run bash run_examples.sh           # [unix]
uv run cmd /c .\run_examples.bat      # [win]
```

The CI runs them on Linux and Windows for each pull request. macOS is only tested every
night on `main`, because GitHub often has no macOS runner available. If your change may
behave differently on macOS, or before a release, start the "Tests and Examples" workflow
by hand on your branch: it also tests macOS.

```bash
gh workflow run testing.yml --ref my-branch
```

## 5. Documentation

The documentation is built with [Zensical](https://zensical.org/) and the
[mkdocstrings](https://mkdocstrings.github.io/) Python handler. To compile it
locally, run:

```bash
cd docs
uv run bash generate_doc.sh
```

Various notebooks are executed during compilation. The documentation can then
be explored in ``docs/_build/html``.

When you add, rename, or remove a Python module under ``src/plaid``, regenerate
the API reference:

```bash
uv run python docs/generate_api_stubs.py
```

The script writes minimal mkdocstrings stubs under ``docs/source/api`` and
rewrites the ``API reference`` ``nav`` block in ``docs/zensical.toml`` (between
the ``AUTO-GENERATED API REFERENCE`` markers). CI (`Documentation` workflow)
re-runs the script and fails if the working tree is not clean, so both the
stubs and the navigation stay in sync with the source layout. The script is
also invoked automatically at the start of ``uv run bash docs/generate_doc.sh``.

## 6. Formatting, linting and type checking

We use [**Ruff**](https://docs.astral.sh/ruff/) for linting and formatting.

The configuration is defined in `ruff.toml`, and some folders like `docs/` and `examples/` are excluded from checks.

You can run Ruff manually as follows:

```bash
uv run ruff --config ruff.toml check . --fix      # auto-fix linting issues
uv run ruff --config ruff.toml format .           # auto-format code
```

The same workflow runs [**Pyright**](https://microsoft.github.io/pyright/) at a
pinned version, and fails on any error. Use Python 3.12, as the CI does:

```bash
uv sync --extra viewer
uvx pyright@1.1.414 --pythonpath .venv/bin/python --level error
```

## 7. Setting up pre-commit

Pre-commit is configured to run the following hooks:

- Ruff check
- Ruff format
- Pytest, when you push only

The selected hooks are defined in the `.pre-commit-config.yaml` file.

To run all hooks manually on the full codebase:

```bash
uv run pre-commit run --all-files
uv run pre-commit run --all-files --hook-stage pre-push
```

You can also run (once):

```bash
uv run pre-commit install
```

## 8. Release process

### 8.1. Github

PLAID builds release artifacts with `uv build` while keeping `setuptools-scm`
as the build backend component responsible for deriving the package version from
Git tags. This preserves automatic tag-to-package-version synchronization and
unique development versions between releases.

To build the wheel and source distribution locally from a fully synchronized
checkout, run:

```bash
uv sync --locked
uv build --wheel --sdist
```

- Create a new release branch from `main` called e.g. `release_0.1.10`
- Update the CHANGELOG

    - Rename the section [Unreleased] to the new version number (e.g., [0.1.10]) followed by the release date (YYYY-MM-DD)
    - Update links at the end of the file

- Create a pull request and request reviews
- Once approved, merge the pull request
- Tag the release (e.g., `git tag 0.1.10`). Important: pull the recently updated `main` branch before creating the tag.
- Create a new release on GitHub

    - Click `Generate release notes`
    - Include a link to the CHANGELOG file at the release tag, e.g.: `https://github.com/PLAID-lib/plaid/blob/0.1.10/CHANGELOG.md`

- Create a new pull request to add a new `Unreleased` section to the CHANGELOG, with sub-sections `Added`, `Changed`, `Fixes`, `Removed`

### 8.2. conda-forge

- Create a fork of https://github.com/conda-forge/plaid-feedstock or sync with the latest changes if you already have a fork
- Update the conda-forge recipe `plaid-feedstock/recipe/meta.yaml`

    - Update the `version` field to the new version number (line 1)
    - Update the SHA256 checksum for the new version (line 9), you can find it in the GitHub action: https://github.com/PLAID-lib/plaid/actions/workflows/checksum_release.yml, don’t take the one in `Digest` section of `Artifacts`, but take the one in the download button
    - Update requirements section if they change in the new version

- Submit a pull request to the conda-forge feedstock repository
- Follow the instructions provided in the PR message

### 8.3. Readthedocs

Just check a version was created for the release tag, it should have automatically triggered a new build on Read the Docs.

## 9. Documentation consistency checks

Before opening a PR that modifies docs or public APIs, run a quick consistency pass:

1. **Build docs locally**

    ```bash
    cd docs
    uv run bash generate_doc.sh
    ```

2. **Validate API references**

    - Ensure documented methods/classes exist in current source.
    - Ensure renamed/removed APIs are either removed from docs or explicitly marked as legacy.

3. **Validate code snippets/imports**

    - Verify documented imports execute against the current package.
    - Prefer snippets that reflect maintained modules under `src/plaid`.

4. **Validate storage-layout claims**

    - Ensure on-disk format docs match current `plaid.storage` behavior.
    - Cross-check against tests/fixtures when updating storage documentation.
