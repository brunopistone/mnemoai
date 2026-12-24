"""Pydantic types shared by built-in MCP tool signatures."""

from typing import Annotated, Never

from pydantic import AfterValidator
from pydantic.json_schema import SkipJsonSchema


def _reject_explicit_null(_value: None) -> Never:
    raise ValueError("Omit this optional argument instead of sending null")


# Python receives the default None when the key is omitted. An explicitly
# supplied value must match the concrete type advertised in the tool schema.
OmittedArgument = Annotated[SkipJsonSchema[None], AfterValidator(_reject_explicit_null)]
