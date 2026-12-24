# %% Imports

from pathlib import Path

import pytest
from pydantic import ValidationError

from plaid.problem_definition import ProblemDefinition

# %% Fixtures


@pytest.fixture()
def problem_definition() -> ProblemDefinition:
    return ProblemDefinition.model_construct(
        input_features=[],
        output_features=[],
        train_split=None,
        test_split=None,
    )


def _valid_problem(**overrides) -> ProblemDefinition:
    data = {
        "input_features": ["in_1"],
        "output_features": ["out_1"],
        "train_split": {"train": [0]},
        "test_split": {"test": [1]},
    }
    return ProblemDefinition(**(data | overrides))


# %% Tests


class Test_ProblemDefinition:
    def test__init__(self, problem_definition):
        print(problem_definition)

    def test_required_fields(self):
        with pytest.raises(ValidationError, match="Field required"):
            ProblemDefinition()

    def test_feature_lists_must_not_be_empty(self):
        base = {
            "train_split": {"train": "all"},
            "test_split": {"test": "all"},
        }
        with pytest.raises(ValidationError, match="input_features must not be empty"):
            ProblemDefinition(
                **base,
                input_features=[],
                output_features=["out"],
            )
        with pytest.raises(ValidationError, match="output_features must not be empty"):
            ProblemDefinition(
                **base,
                input_features=["in"],
                output_features=[],
            )

    # -------------------------------------------------------------------------#

    def test_from_mapping_validates_and_normalizes(self):
        loaded = ProblemDefinition.model_validate(
            {
                "input_features": ["in_b", "in_a"],
                "output_features": ["out_b", "out_a"],
                "train_split": {"train_0": [0, 1]},
                "test_split": {"test_0": [2]},
            }
        )

        assert loaded.input_features == ["in_a", "in_b"]
        assert loaded.output_features == ["out_a", "out_b"]
        assert loaded.train_split == {"train_0": [0, 1]}
        assert loaded.test_split == {"test_0": [2]}

    def test_from_path_loads_single_yaml_file(self, tmp_path: Path):
        file_path = tmp_path / "problem.yaml"
        file_path.write_text(
            "input_features:\n"
            "  - in_1\n"
            "output_features:\n"
            "  - out_1\n"
            "train_split:\n"
            "  train: [0]\n"
            "test_split:\n"
            "  test: [1]\n",
            encoding="utf-8",
        )

        loaded = ProblemDefinition.from_path(file_path)

        assert loaded.train_split == {"train": [0]}
        assert loaded.test_split == {"test": [1]}

    def test_from_path_adds_yaml_suffix(self, tmp_path: Path):
        file_path = tmp_path / "problem.yaml"
        file_path.write_text(
            "input_features: [in_1]\n"
            "output_features: [out_1]\n"
            "train_split:\n"
            "  train: all\n"
            "test_split:\n"
            "  test: all\n",
            encoding="utf-8",
        )

        loaded = ProblemDefinition.from_path(tmp_path / "problem")

        assert loaded.input_features == ["in_1"]

    def test_from_path_rejects_old_name_key(self, tmp_path: Path):
        file_path = tmp_path / "problem_with_name.yaml"
        file_path.write_text(
            "name: pb\n"
            "input_features: [in_1]\n"
            "output_features: [out_1]\n"
            "train_split:\n"
            "  train: all\n"
            "test_split:\n"
            "  test: all\n",
            encoding="utf-8",
        )

        with pytest.raises(ValidationError, match="extra_forbidden"):
            ProblemDefinition.from_path(file_path)

    def test_from_path_unknown_key_raises(self, tmp_path: Path):
        file_path = tmp_path / "problem_with_unknown.yaml"
        file_path.write_text(
            "input_features: [in_1]\n"
            "output_features: [out_1]\n"
            "train_split:\n"
            "  train: all\n"
            "test_split:\n"
            "  test: all\n"
            "unknown_key: value\n",
            encoding="utf-8",
        )

        with pytest.raises(ValidationError, match="extra_forbidden"):
            ProblemDefinition.from_path(file_path)

    def test_from_path_non_existing_file(self):
        with pytest.raises(FileNotFoundError):
            ProblemDefinition.from_path(Path("non_existing_path"))

    def test_from_path_rejects_directory(self, tmp_path: Path):
        with pytest.raises(IsADirectoryError, match="Expected a YAML file path"):
            ProblemDefinition.from_path(tmp_path)

    def test_feature_validators_reject_duplicates(self):
        with pytest.raises(
            ValidationError, match="duplicated values in input_features"
        ):
            ProblemDefinition(
                input_features=["a", "a"],
                output_features=["out"],
                train_split={"train": "all"},
                test_split={"test": "all"},
            )

        with pytest.raises(
            ValidationError, match="duplicated values in output_features"
        ):
            ProblemDefinition(
                input_features=["in"],
                output_features=["a", "a"],
                train_split={"train": "all"},
                test_split={"test": "all"},
            )

    def test_feature_validators_reject_input_output_overlap(self):
        with pytest.raises(
            ValidationError, match="features cannot be both input and output"
        ):
            ProblemDefinition(
                input_features=["shared"],
                output_features=["shared"],
                train_split={"train": "all"},
                test_split={"test": "all"},
            )

    def test_split_replacement_logs_warning(self, problem_definition, caplog):
        problem_definition.train_split = {"train_0": [0, 1]}
        with caplog.at_level("WARNING"):
            problem_definition.train_split = {"train_1": [2, 3]}

        assert "already exists -> data will be replaced" in caplog.text

    def test_split_fields_are_plain_dictionaries(self, problem_definition):
        problem_definition.train_split = {"train_0": [0, 1, 2]}
        problem_definition.test_split = {"test_0": [3, 4]}

        assert problem_definition.train_split == {"train_0": [0, 1, 2]}
        assert problem_definition.test_split == {"test_0": [3, 4]}

    def test_add_feature_identifiers_duplicate_checks(self, problem_definition):
        problem_definition.add_input_features(["in_1", "in_2"])
        with pytest.raises(ValueError, match="in_1 is already in"):
            problem_definition.add_input_features("in_1")
        with pytest.raises(
            ValueError, match="Some input features share the same identifier"
        ):
            problem_definition.add_input_features(["x", "x"])

        problem_definition.add_output_features(["out_1", "out_2"])
        with pytest.raises(ValueError, match="out_1 is already in"):
            problem_definition.add_output_features("out_1")
        with pytest.raises(
            ValueError, match="Some output features share the same identifier"
        ):
            problem_definition.add_output_features(["y", "y"])

    # -------------------------------------------------------------------------#
    def test_split(self, problem_definition):
        problem_definition.train_split = {"train_0": [0, 1, 2]}
        problem_definition.test_split = {"test-1": [3, 4]}
        assert problem_definition.train_split == {"train_0": [0, 1, 2]}
        assert problem_definition.test_split == {"test-1": [3, 4]}

    def test_save_and_load_keep_yaml_suffix(self, tmp_path: Path):
        problem = ProblemDefinition(
            input_features=["in_1"],
            output_features=["out_1"],
            train_split={"train": [0]},
            test_split={"test": [1]},
        )
        file_path = tmp_path / "problem.yaml"
        problem.save_to_file(file_path)

        loaded = ProblemDefinition.from_path(file_path)

        saved_text = file_path.read_text(encoding="utf-8")
        assert "name:" not in saved_text
        assert loaded.train_split == {"train": [0]}
        assert loaded.test_split == {"test": [1]}

    def test_save_to_file_rejects_directory(self, tmp_path: Path):
        problem = ProblemDefinition(
            input_features=["in_1"],
            output_features=["out_1"],
            train_split={"train": [0]},
            test_split={"test": [1]},
        )

        with pytest.raises(IsADirectoryError, match="Expected a YAML file path"):
            problem.save_to_file(tmp_path)

    @pytest.mark.parametrize("name", ["pb_0.5", "pb_0.7.yaml", "pb.yml"])
    def test_save_and_load_keep_dotted_names(self, tmp_path: Path, name: str):
        expected = name if name.endswith(".yaml") else f"{name}.yaml"
        other = _valid_problem(input_features=["other"])
        other.save_to_file(tmp_path / "pb_0.yaml")
        other.save_to_file(tmp_path / "pb_0.9")
        problem = _valid_problem()
        problem.save_to_file(tmp_path / name)

        assert {p.name for p in tmp_path.iterdir()} == {
            "pb_0.yaml",
            "pb_0.9.yaml",
            expected,
        }
        assert ProblemDefinition.from_path(tmp_path / name) == problem
        assert ProblemDefinition.from_path(tmp_path / "pb_0.9") == other

    def test_from_path_does_not_load_another_dotted_name(self, tmp_path: Path):
        _valid_problem().save_to_file(tmp_path / "pb_0.yaml")
        with pytest.raises(FileNotFoundError, match=r"pb_0\.5\.yaml") as error:
            ProblemDefinition.from_path(tmp_path / "pb_0.5")
        # plaid 1.1.0 wrote ``pb_0.5`` there, but also ``pb_0.7``.
        assert str(tmp_path / "pb_0.yaml") in str(error.value)

    def test_save_to_file_writes_utf8(self, tmp_path: Path, monkeypatch):
        opened = []
        path_open = Path.open

        def spy(self, *args, **kwargs):
            opened.append(kwargs.get("encoding"))
            return path_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", spy)
        _valid_problem(input_features=["\u00e9t\u00e9"]).save_to_file(tmp_path / "pb")
        assert opened == ["utf-8"]
        assert "\u00e9t\u00e9".encode() in (tmp_path / "pb.yaml").read_bytes()

    def test_from_path_reads_existing_yml_file(self, tmp_path: Path):
        problem = _valid_problem()
        problem.save_to_file(tmp_path / "pb.yaml")
        (tmp_path / "pb.yaml").rename(tmp_path / "pb.yml")
        assert ProblemDefinition.from_path(tmp_path / "pb.yml") == problem

    @pytest.mark.parametrize("field", ["input_features", "output_features"])
    def test_feature_validators_reject_bare_string(self, field: str):
        with pytest.raises(ValidationError, match=f"{field} must be a list"):
            _valid_problem(**{field: "angle"})

    @pytest.mark.parametrize("field", ["input_features", "output_features"])
    def test_feature_validators_reject_duplicates_after_strip(self, field: str):
        with pytest.raises(ValidationError, match=f"duplicated values in {field}"):
            _valid_problem(**{field: ["a", " a"]})

    @pytest.mark.parametrize("kind", ["input", "output"])
    @pytest.mark.parametrize("case", ["overlap", "padded overlap", "known", "twice"])
    def test_rejected_add_leaves_problem_unchanged(self, kind: str, case: str):
        problem = _valid_problem()
        before = problem.model_dump()
        own, other = ("in_1", "out_1") if kind == "input" else ("out_1", "in_1")
        rejected = {
            "overlap": other,
            "padded overlap": f" {other}",
            "known": own,
            "twice": "new",
        }[case]

        with pytest.raises(ValueError):
            getattr(problem, f"add_{kind}_features")(["new", rejected])

        assert problem.model_dump() == before

    def test_problem_reloads_after_adds(self, tmp_path: Path):
        problem = _valid_problem()
        problem.add_input_features(["in_3", "in_2"])
        problem.add_output_features("out_0")
        problem.save_to_file(tmp_path / "pb")

        assert problem.input_features == ["in_1", "in_2", "in_3"]
        assert problem.output_features == ["out_0", "out_1"]
        assert ProblemDefinition.from_path(tmp_path / "pb") == problem


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("input_features", ["b"]),
        ("output_features", ["a"]),
        ("input_features", []),
        ("train_split", {"train": "some"}),
    ],
)
def test_refused_assignment_leaves_the_object_unchanged(name, value):
    problem = ProblemDefinition(
        input_features=["a"],
        output_features=["b"],
        train_split={"train": "all"},
        test_split={"test": [0]},
    )
    before = problem.model_dump()
    with pytest.raises(ValidationError):
        setattr(problem, name, value)
    assert problem.model_dump() == before
    problem.input_features = ["c"]
    assert problem.input_features == ["c"]
