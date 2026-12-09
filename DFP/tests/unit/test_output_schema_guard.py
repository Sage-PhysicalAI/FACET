import importlib.util
from pathlib import Path

# Load the non-package script directly without modifying sys.path.
_spec = importlib.util.spec_from_file_location(
    "check_version_guard",
    Path(__file__).parent.parent.parent / "scripts" / "check_version_guard.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SCHEMA_AFFECTING_PATHS = _mod.SCHEMA_AFFECTING_PATHS
check_guard = _mod.check_guard


def test_guard_covers_output_serialization_modules():
    assert SCHEMA_AFFECTING_PATHS == {
        "dfp/io/__init__.py",
        "dfp/io/results.py",
        "dfp/utils/serialization.py",
    }


def test_schema_change_without_bump_fails():
    assert check_guard(["dfp/io/results.py"], 5, 5)
    assert check_guard(["dfp/utils/serialization.py"], 5, 5)


def test_schema_change_with_bump_passes():
    assert not check_guard(["dfp/io/results.py"], 4, 5)


def test_behavior_change_does_not_require_schema_bump():
    assert not check_guard(["dfp/filters/base.py"], 5, 5)
    assert not check_guard(["dfp/runner/pipeline.py"], 5, 5)


def test_golden_fixture_change_requires_schema_bump():
    path = "tests/golden/expected/episodes.jsonl"
    assert check_guard([path], 5, 5)
    assert not check_guard([path], 4, 5)


def test_version_must_strictly_increase():
    assert check_guard(["dfp/io/results.py"], 5, 4)
