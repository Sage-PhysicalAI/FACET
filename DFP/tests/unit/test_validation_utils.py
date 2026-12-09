import numpy as np
import pytest

import dfp.filters.base as filter_base
from dfp.utils.validation import (
    coerce_integral_at_least,
    is_finite_number,
    is_integral,
    is_strict_int,
    is_strict_int_at_least,
    require,
    require_strict_int_at_least,
)


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_is_strict_int_rejects_non_integer_values_and_bools(value):
    assert not is_strict_int(value)


def test_is_strict_int_accepts_integers():
    assert is_strict_int(0)
    assert is_strict_int(-1)


def test_strict_integer_minimum_keeps_bool_and_numpy_integer_out():
    assert is_strict_int_at_least(2, 2)
    assert not is_strict_int_at_least(1, 2)
    assert not is_strict_int_at_least(True, 1)
    assert not is_strict_int_at_least(np.int64(2), 1)


def test_integral_validation_accepts_and_normalizes_numpy_integer():
    value = np.int64(2)
    assert is_integral(value)
    result = coerce_integral_at_least(value, "count", 1)
    assert result == 2
    assert type(result) is int


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_coerce_integral_rejects_non_integral_values(value):
    with pytest.raises(ValueError, match="count must be an integer"):
        coerce_integral_at_least(value, "count", 0)


def test_coerce_integral_preserves_minimum_error_contract():
    with pytest.raises(ValueError, match=r"^count must be >= 2, got 1$"):
        coerce_integral_at_least(1, "count", 2)


def test_require_preserves_the_supplied_error_message():
    with pytest.raises(ValueError, match="^field must be positive$"):
        require(False, "field must be positive")

    require(True, "unused")


def test_require_strict_integer_minimum_includes_field_and_value():
    with pytest.raises(ValueError, match=r"^count must be int >= 1, got True$"):
        require_strict_int_at_least(True, "count", 1)

    require_strict_int_at_least(1, "count", 1)


def test_filter_base_keeps_validation_compatibility_exports():
    assert filter_base.is_strict_int is is_strict_int
    assert filter_base.require is require


@pytest.mark.parametrize("value", [0, 1, -1.5, 1e300])
def test_is_finite_number_accepts_finite_int_and_float(value):
    assert is_finite_number(value)


@pytest.mark.parametrize(
    "value",
    [True, False, float("nan"), float("inf"), "1", None, 10**400, -(10**400)],
)
def test_is_finite_number_rejects_bool_non_number_and_non_finite(value):
    assert not is_finite_number(value)
