"""Pydantic models and helpers for dataset ``infos`` metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

# Version of the storage format, written only by datasets that plaid 1.1.0 misreads, see
# ``uses_new_format``. That version refuses the unknown field instead of misreading them.
FORMAT_VERSION = 2


class DataProduction(
    BaseModel,
    revalidate_instances="always",
    str_strip_whitespace=True,
    validate_assignment=True,
    extra="forbid",
):
    """Dataset production context metadata."""

    type: str | None = None
    physics: str | None = None
    simulator: str | None = None
    hardware: str | None = None
    computation_duration: str | None = None
    script: str | None = None
    contact: str | None = None


# Order used when serializing to YAML.
_KEY_ORDER = (
    "owner",
    "license",
    "data_production",
    "data_description",
    "num_samples",
    "format_version",
    # Last, since it is required: a truncated file is then always refused.
    "storage_backend",
)


def _num_samples_sort_key(key: str) -> tuple[int, str]:
    """Return the serialization sort key for ``num_samples`` split names."""
    if key.startswith("train"):
        return (0, key)
    if key.startswith("test"):
        return (1, key)
    return (2, key)


def _sort_num_samples_keys(num_samples: dict[str, int]) -> dict[str, int]:
    """Sort ``num_samples`` with train* keys first, then test*, then others."""
    return {
        key: num_samples[key] for key in sorted(num_samples, key=_num_samples_sort_key)
    }


class Infos(
    BaseModel,
    revalidate_instances="always",
    str_strip_whitespace=True,
    validate_assignment=True,
    extra="forbid",
):
    """Structured representation of a PLAID dataset ``infos`` payload."""

    owner: str
    license: str
    data_production: DataProduction | None = None
    data_description: str | None = None
    num_samples: dict[str, int] = Field(default_factory=dict)
    format_version: int | None = None
    storage_backend: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _check_format_version(cls, data: Any) -> Any:
        """Refuse a newer format before its other unknown fields are reported."""
        version = data.get("format_version") if isinstance(data, dict) else None
        if isinstance(version, int) and version > FORMAT_VERSION:
            raise ValueError(
                f"This dataset uses version {version} of the PLAID storage format, but "
                f"this version of plaid only reads up to version {FORMAT_VERSION}: "
                "please upgrade plaid"
            )
        return data

    @classmethod
    def print_available_fields(cls) -> None:
        """Print the public constructor fields accepted by :class:`Infos`."""
        print("Infos fields:")
        for field_name in cls.model_fields:
            print(f"  - {field_name}")
            if field_name in {"num_samples", "format_version", "storage_backend"}:
                print("    note: automatically filled when calling save_to_disk")
            if field_name == "data_production":
                print("    subfields:")
                for subfield_name in DataProduction.model_fields:
                    print(f"      - {subfield_name}")

    def require_persisted(self) -> Infos:
        """Validate fields that must exist in persisted dataset infos.

        ``num_samples`` and ``storage_backend`` are derived by storage writers
        when a dataset is saved, so they are optional while users prepare an
        ``Infos`` object.  Once infos are loaded from disk or the Hub, however,
        readers need both fields to select the backend and split sizes.
        """
        if "num_samples" not in self.model_fields_set:
            raise ValueError("Missing required persisted infos field: 'num_samples'")
        if "storage_backend" not in self.model_fields_set or not self.storage_backend:
            raise ValueError(
                "Missing required persisted infos field: 'storage_backend'"
            )
        return self

    @classmethod
    def validate_authorized_only(cls, infos: dict[str, Any]) -> Infos:
        """Validate schema/authorized keys without enforcing required sections."""
        normalized = dict(infos)
        had_owner = "owner" in normalized
        had_license = "license" in normalized
        had_num_samples = "num_samples" in normalized
        had_storage_backend = "storage_backend" in normalized
        if not had_owner:
            normalized["owner"] = "__placeholder__"
        if not had_license:
            normalized["license"] = "__placeholder__"
        if not had_num_samples:
            normalized["num_samples"] = {}
        if not had_storage_backend:
            normalized["storage_backend"] = "__placeholder__"
        try:
            model = cls.model_validate(normalized)
        except ValidationError as exc:
            for error in exc.errors():
                if error.get("type") in {
                    "extra_forbidden",
                    "unexpected_keyword_argument",
                }:
                    loc = ".".join(str(p) for p in error.get("loc", ()))
                    raise KeyError(f"Unauthorized infos key: {loc!r}") from exc
            raise

        if not had_owner:
            model.owner = ""
        if not had_license:
            model.license = ""
        if not had_num_samples:
            model.num_samples = {}
        if not had_storage_backend:
            model.storage_backend = ""
        return model

    @classmethod
    def validate_required_only(cls, infos: dict[str, Any]) -> None:
        """Validate entries required for persisted dataset infos."""
        cls.model_validate(infos).require_persisted()

    @classmethod
    def validate_persisted(cls, infos: dict[str, Any]) -> Infos:
        """Validate and return complete infos loaded from persisted storage."""
        return cls.model_validate(infos).require_persisted()

    @classmethod
    def normalize_mapping(cls, infos: dict[str, Any]) -> dict[str, Any]:
        """Validate and return a normalized deep copy of infos."""
        model = cls.model_validate(infos)
        return model.model_dump(exclude_none=True)

    # ------------------------------------------------------------------
    # Disk I/O
    # ------------------------------------------------------------------

    @classmethod
    def from_path(cls, path: str | Path, require_persisted: bool = True) -> Infos:
        """Load and validate an :class:`Infos` from a YAML file.

        Args:
            path: Path to the YAML file (typically ``infos.yaml``). ``.yaml``
                is appended if the name does not end with it, unless only the
                path as given exists.
            require_persisted: When True, require storage-derived metadata
                fields expected in a complete on-disk dataset.

        Returns:
            Validated :class:`Infos` instance.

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
            raise FileNotFoundError(f'File "{path}" does not exist. Abort')

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}

        infos = cls.model_validate(data)
        if require_persisted:
            infos.require_persisted()
        return infos

    def save_to_file(self, path: str | Path) -> None:
        """Save infos to ``path`` as a YAML file.

        Args:
            path: File path where the YAML will be written. ``.yaml`` is
                appended if the name does not end with it.

        Raises:
            IsADirectoryError: If ``path`` points to a directory.
        """
        self.require_persisted()

        path = Path(path)
        if path.is_dir():
            raise IsADirectoryError(
                f'Expected a YAML file path, got directory "{path}"'
            )

        if path.suffix != ".yaml":
            path = path.with_name(f"{path.name}.yaml")

        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump(exclude_none=True, exclude_unset=True)
        if "num_samples" in data:
            data["num_samples"] = _sort_num_samples_keys(data["num_samples"])
        ordered_data = {key: data[key] for key in _KEY_ORDER if key in data}

        # Preserve any future fields.
        for key, value in data.items():
            if key not in ordered_data:
                ordered_data[key] = value

        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                ordered_data,
                file,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )
