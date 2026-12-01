"""
Copyright (C) 2026 The HYPERONNX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from inspect import Signature
from numbers import Integral, Real
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from onnx import ModelProto
from torch import Tensor
from torch.nn import Module
from torch.utils.hooks import RemovableHandle

type AnyTensor = Tensor | tuple["AnyTensor", ...] | dict[str, "AnyTensor"]
type HookCallback = Callable[
    [Module, tuple[Tensor], dict[str, AnyTensor], AnyTensor], None
]
type AttributeValue = (
    int | float | str | Sequence[int] | Sequence[float] | Sequence[str]
)
"""An attribute of a function call site, as a hierarchical module declares it
in ``onnx_attributes``: a number, a string or a list of either; a bool is an
int. :func:`normalize_attributes` tells what it takes as one."""


class ExportStatus(Enum):
    """The status of exporting a module."""

    INITED = 0
    FORWARDED = 1
    IN_EXPORTING = 2
    EXPORTED = 3


class ModuleSpec(TypedDict):
    """The specification of a module to be exported into onnx."""

    name: str  # name of the module
    type_name: str  # onnx type name of the module
    signature: Signature  # signature of the module's forward method
    args: tuple[Tensor, ...]  # input args of the module
    kwargs: NotRequired[dict[str, AnyTensor]]  # input kwargs of the module
    output: NotRequired[AnyTensor]  # output of the module
    handle: NotRequired[RemovableHandle]  # registered hook handle
    onnx: NotRequired[ModelProto | Path]  # exported onnx of the module
    status: ExportStatus  # keep each module only export once
    output_need_to_restore: bool  # whether the output is tuplized
    input_names: list[str]  # input names of the module
    output_names: list[str]  # output names of the module
    attributes: NotRequired[dict[str, AttributeValue]]  # attributes of the call node
    unused_inputs: tuple[str, ...]  # input that been optimized out
    unused_outputs: tuple[str, ...]  # output that been optimized out
    loops: int  # current loop count, i.e. an RNN call sequence
    loop_outputs: list[AnyTensor]  # the output of each loop iter


def _module_spec_defaultdict_factory():
    return ModuleSpec(
        name="",
        type_name="",
        signature=Signature(),
        args=(),
        status=ExportStatus.INITED,
        output_need_to_restore=False,
        input_names=[],
        output_names=[],
        unused_inputs=(),
        unused_outputs=(),
        loops=0,
        loop_outputs=[],
    )


def default_module_spec() -> defaultdict[Module, ModuleSpec]:
    """Create a defaultdict with type Dict[Module, ModuleSpec]"""

    return defaultdict(_module_spec_defaultdict_factory)


_INT64 = 1 << 63  # the range of an onnx int


def _attribute_scalar(value: object) -> int | float | str:
    if isinstance(value, str):
        return str(value)  # a subclass (numpy's str_) is a plain str from here on
    if isinstance(value, Integral):  # a bool is one too: onnx has no bool attribute
        number = int(value)
        if not -_INT64 <= number < _INT64:
            raise TypeError(f"{number} is beyond the range of an onnx int")
        return number
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"a {type(value).__name__} is no attribute value")


def normalize_attributes(
    attributes: Mapping[str, object] | None, owner: str = ""
) -> dict[str, AttributeValue]:
    """Bring the attributes a hierarchical module declares for its call site
    to the types an onnx attribute is made of, or name what is no one.

    Takes a number (numpy's too; an int within int64), a string, and a
    sequence of either holding one type (a tuple becomes a list), under
    string names. Anything else is a ``TypeError`` naming the attribute,
    and ``owner``, the module it belongs to.

    Args:
        attributes: what ``module.onnx_attributes()`` returned.
        owner: the module's type name, for the error message.

    Returns:
        Dict[str, AttributeValue]: the attributes as int, float, str and
            lists of them.
    """
    if attributes is None:
        return {}
    if not isinstance(attributes, Mapping):
        raise TypeError(
            f"onnx_attributes of {owner} returns a dict, "
            f"not a {type(attributes).__name__}"
        )
    where = f" of {owner}" if owner else ""
    normalized: dict[str, AttributeValue] = {}
    for name, value in attributes.items():
        try:
            if not isinstance(name, str):
                raise TypeError(f"its name is {type(name).__name__}, not str")
            if isinstance(value, Sequence) and not isinstance(
                value, (str, bytes, bytearray)
            ):
                items = [_attribute_scalar(item) for item in value]
                if not items:
                    raise TypeError("an empty sequence has no type")
                if len({type(item) for item in items}) > 1:
                    raise TypeError("a sequence holds one type")
                normalized[name] = cast(AttributeValue, items)
            else:
                normalized[name] = _attribute_scalar(value)
        except TypeError as ex:
            raise TypeError(f"onnx attribute {name!r}{where}: {ex}") from ex
    return normalized


def attribute_kind(value: AttributeValue) -> type:
    """The type an attribute value holds, to name it the way an exporter
    wants: an element's if it is a list, the value's own otherwise."""
    return type(value[0] if isinstance(value, list) else value)
