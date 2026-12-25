"""Implementation of the `ProblemDefinition` class."""
# %% Imports

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ValidationError, field_validator, model_validator

# %% Globals

logger = logging.getLogger(__name__)

_KEY_ORDER = [
    "input_features",
    "output_features",
    "train_split",
    "test_split",
]


def _normalize_features(v, field: str) -> list[str]:
    if isinstance(v, str):
        raise ValueError(f"{field} must be a list of strings, not a single string")
    if not v:
        raise ValueError(f"{field} must not be empty")
    # Strip here as pydantic does later, so that " a" and "a" count as duplicates.
    features = sorted({str(feature).strip() for feature in set(v)})
    if len(features) != len(v):
        raise ValueError(f"duplicated values in {field}")
    return features


class ProblemDefinition(
    BaseModel,
    revalidate_instances="always",
    str_strip_whitespace=True,
    validate_assignment=True,
    extra="forbid",
):
    """Defines the input and output features for a machine learning problem."""

    input_features: list[str]
    output_features: list[str]
    train_split: dict[str, Sequence[int] | Literal["all"]]
    test_split: dict[str, Sequence[int] | Literal["all"]]

    @classmethod
    def from_path(cls, path: str | Path) -> "ProblemDefinition":
        """Load and validate one problem definition from a YAML file.

        Args:
            path: Path to the problem-definition YAML file. ``.yaml`` is appended
                if the name does not end with it, unless only the path as given
                exists.

        Returns:
            Validated problem definition instance.

        Raises:
            FileNotFoundError: If the resolved YAML file does not exist.
            IsADirectoryError: If ``path`` points to a directory.
        """
        path = Path(path)
        if path.is_dir():
            raise IsADirectoryError(
                f'Expected a YAML file path, got directory "{path}"'
            )
        if path.suffix != ".yaml":
            yaml_path = path.with_name(f"{path.name}.yaml")
            # An existing file with another suffix, such as ``.yml``, is read as is.
            if yaml_path.exists() or not path.exists():
                path = yaml_path
        if not path.exists():
            message = f'File "{path}" does not exist. Abort'
            # plaid 1.1.0 replaced what follows the last dot: `pb_0.5` gave `pb_0.yaml`.
            old_path = path.with_suffix("").with_suffix(".yaml")
            if old_path != path and old_path.exists():
                message += (
                    f'. If plaid 1.1.0 or older saved it as "{old_path}", load that '
                    "file or rename it"
                )
            raise FileNotFoundError(message)

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}

        return cls.model_validate(data)

    @field_validator("input_features", mode="before")
    @classmethod
    def normalize_input_features(cls, v):
        """Normalize input features identifiers by ensuring they are unique and sorted."""
        return _normalize_features(v, "input_features")

    @field_validator("output_features", mode="before")
    @classmethod
    def normalize_output_features(cls, v):
        """Normalize output features identifiers by ensuring they are unique and sorted."""
        return _normalize_features(v, "output_features")

    @model_validator(mode="after")
    def validate_no_input_output_overlap(self) -> Self:
        """Ensure a feature is not both an input and an output."""
        overlap = set(self.input_features) & set(self.output_features)
        if overlap:
            raise ValueError(
                f"features cannot be both input and output: {sorted(overlap)}"
            )
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Override attribute setting to log warnings when split fields are replaced."""
        if name in ["train_split", "test_split"]:
            current_value = getattr(self, name, None)
            if (
                current_value is not None
                and value is not None
                and current_value != value
            ):
                logger.warning("'%s' already exists -> data will be replaced", name)

        before = self.__dict__.copy()
        try:
            super().__setattr__(name, value)
        except ValidationError:
            # pydantic runs the model validators after it changed the fields.
            object.__setattr__(self, "__dict__", before)
            raise

    def _add_features(
        self, kind: Literal["input", "output"], features: str | Sequence[str]
    ) -> None:
        """Check all ``features``, then add them to the ``kind`` features."""
        current, other = self.input_features, self.output_features
        if kind == "output":
            current, other = other, current

        if isinstance(features, str):
            features = [features]
        features = [str(feature).strip() for feature in features]

        if len(set(features)) != len(features):
            raise ValueError(f"Some {kind} features share the same identifier")
        for feature in features:
            if feature in current:
                raise ValueError(f"{feature} is already in self.{kind}_features")
        overlap = set(features) & set(other)
        if overlap:
            raise ValueError(
                f"features cannot be both input and output: {sorted(overlap)}"
            )

        current[:] = sorted([*current, *features])

    def add_input_features(self, inputs: str | Sequence[str]) -> None:
        """Add input features identifiers to the problem.

        Args:
            inputs (Sequence[str] or str ): A list of or a single input feature identifier to add.

        Raises:
            ValueError: If some :code:`inputs` are duplicated, already present, or
                also output features. The problem is then left unchanged.

        Example:
            .. code-block:: python

                from plaid.problem_definition import ProblemDefinition
                problem = ProblemDefinition(
                    input_features=["angle"],
                    output_features=["pressure"],
                    train_split={"train": "all"},
                    test_split={"test": "all"},
                )
                input_features = ['omega', 'mach']
                problem.add_input_features(input_features)

                # or for a single feature

                problem.add_input_features("altitude")
        """
        self._add_features("input", inputs)

    def add_output_features(self, outputs: str | Sequence[str]) -> None:
        """Add output features identifiers to the problem.

        Args:
            outputs (Sequence[str] or str ): A list of or a single input feature identifier to add.

        Raises:
            ValueError: If some :code:`outputs` are duplicated, already present, or
                also input features. The problem is then left unchanged.

        Example:
            .. code-block:: python

                from plaid.problem_definition import ProblemDefinition
                problem = ProblemDefinition(
                    input_features=["angle"],
                    output_features=["pressure"],
                    train_split={"train": "all"},
                    test_split={"test": "all"},
                )
                output_features = ['temperature', 'velocity']
                problem.add_output_features(output_features)

                # or for a single feature

                problem.add_output_features("density")
        """
        self._add_features("output", outputs)

    def save_to_file(self, path: str | Path) -> None:
        """Save problem information, inputs, outputs, and split to the specified file in YAML format.

        Args:
            path (Union[str,Path]): The filepath where the problem information will be saved.
                ``.yaml`` is appended if the name does not end with it.

        Example:
            .. code-block:: python

                from plaid import ProblemDefinition
                problem = ProblemDefinition(
                    input_features=["angle"],
                    output_features=["pressure"],
                    train_split={"train": "all"},
                    test_split={"test": "all"},
                )
                problem.save_to_file("/path/to/save_file")
        """
        path = Path(path)
        if path.is_dir():
            raise IsADirectoryError(
                f'Expected a YAML file path, got directory "{path}"'
            )

        if path.suffix != ".yaml":
            path = path.with_name(f"{path.name}.yaml")

        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump()
        ordered_data = {key: data[key] for key in _KEY_ORDER if key in data}

        # Save infos
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                ordered_data,
                file,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )
