import subprocess
import sys


def test_package_importable():
    import dfp  # noqa: F401


def test_output_schema_version():
    from dfp.io.results import OUTPUT_SCHEMA_VERSION

    assert isinstance(OUTPUT_SCHEMA_VERSION, int)


def test_output_schema_version_is_exact():
    from dfp.io.results import OUTPUT_SCHEMA_VERSION

    assert OUTPUT_SCHEMA_VERSION == 9


def test_cli_entry_help():
    proc = subprocess.run(
        [sys.executable, "-m", "dfp.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    for sub in ("run", "aggregate", "inspect", "collection"):
        assert sub in proc.stdout
