"""Type-narrowing assertions for values returned by optional lookups."""

from typing import TypeVar

_T = TypeVar("_T")


def require_value(value: _T | None) -> _T:
    """Require a value while evaluating its lookup only once."""
    assert value is not None
    return value


def require_instance(value: object, expected: type[_T]) -> _T:
    """Check the concrete response or fixture type before using its specific API."""
    assert isinstance(value, expected)
    return value
