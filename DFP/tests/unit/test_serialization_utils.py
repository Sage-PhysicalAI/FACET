import pytest

from dfp.utils.serialization import (
    canonical_json,
    canonical_json_bytes,
    canonical_json_line_bytes,
    canonical_jsonl_bytes,
)


def test_canonical_json_helpers_preserve_exact_encoding_contract():
    value = {"b": "é", "a": {"y": 2, "x": 1}}
    expected = '{"a":{"x":1,"y":2},"b":"é"}'
    assert canonical_json(value) == expected
    assert canonical_json_bytes(value) == expected.encode("utf-8")
    assert canonical_json_line_bytes(value) == (expected + "\n").encode("utf-8")


def test_canonical_jsonl_bytes_terminates_every_row():
    rows = ({"index": index} for index in range(2))
    assert canonical_jsonl_bytes(rows) == b'{"index":0}\n{"index":1}\n'


def test_canonical_json_rejects_nonfinite_numbers():
    with pytest.raises(ValueError):
        canonical_json({"value": float("nan")})
