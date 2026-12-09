"""Public CLI parsing, help isolation and execution status compatibility."""

from pathlib import Path
from typing import Any
from unittest.mock import patch
import json
import subprocess
import sys

import pytest

from dap.cli import build_parser, main
from dap.contracts import canonical_json
from dap.execution.plan import build_plan
from dap.execution.serialization import compact_plan


@pytest.mark.parametrize('command', ['run', 'publish', 'progress'])
def test_plan_commands_require_explicit_plan(command: str) -> None:
    """A missing plan never falls through to an implicit job or model launch."""
    parser = build_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args([command])
    assert error.value.code == 2
    args = parser.parse_args([command, '--plan', 'job.json'])
    assert args.plan == Path('job.json')


def test_help_does_not_load_models_or_connect_ray() -> None:
    """Help remains usable without importing GPU backends or starting a runtime."""
    script = '''
import sys
from dap.cli import main
try:
    main(['--help'])
except SystemExit as error:
    assert error.code == 0
assert 'torch' not in sys.modules
assert 'ray' not in sys.modules
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
    for command in ('plan', 'run', 'publish', 'progress', 'export'):
        assert command in result.stdout


@pytest.mark.parametrize('command', ['run', 'publish'])
@pytest.mark.parametrize('result,expected', [({'computed': 1}, 0), ({'failed': 1}, 1), ({'status': 'partial'}, 1)])
def test_execution_exit_codes_and_json(
    command: str, result: dict[str, Any], expected: int,
    run_config: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Both execution paths preserve partial exit codes and machine-readable output."""
    plan = tmp_path / 'plan.json'
    plan.write_bytes(canonical_json(compact_plan(build_plan(run_config))))
    with patch('dap.execution.runner.run_plan', return_value=result) as run:
        assert main([command, '--plan', str(plan)]) == expected
    assert json.loads(capsys.readouterr().out) == result
    assert run.call_args.kwargs == ({'publication_only': True} if command == 'publish' else {})
