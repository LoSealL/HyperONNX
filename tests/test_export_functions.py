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

# pylint: disable=missing-class-docstring,missing-function-docstring

from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import helper
from onnx.helper import (
    make_function,
    make_graph,
    make_model,
    make_node,
    make_operatorsetid,
    make_tensor_value_info,
)
from onnxifier import ONNXIFIER_OPSET, OnnxGraph, PassManager

from hyperonnx import export_hyper_onnx, hyper_export
from hyperonnx.hyper_export import _get_output_names
from hyperonnx.typing import normalize_attributes


class ModuleLvl2(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, attr1, attr2=2):
        return x * attr1 + y * attr2, x + y


class ModuleLvl1(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(1, 1, 1)
        self.body = torch.nn.ModuleList([ModuleLvl2(), ModuleLvl2()])

    def forward(self, x):
        y = self.head(x)
        z1, z2 = x, y
        for i, net in enumerate(self.body):
            z1, z2 = net(z1, z2, attr1=i, attr2=i + 1)
        return {
            "z1": z1,
            "z2": z2,
        }


class ModuleTop(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 1, bias=False)
        self.body = ModuleLvl1()

    def forward(self, x):
        x = self.body(self.head(x))
        return x


def build_hyber_onnx():
    HYPER_DOMAIN = "hyper"

    func1_node = make_node("Foo1", ["x"], ["y", "y2"], name="foo1", domain=HYPER_DOMAIN)
    func2_node = make_node("Foo2", ["x"], ["y", "y2"], name="foo2", domain=HYPER_DOMAIN)

    g = make_graph(
        [func1_node],
        "test",
        [make_tensor_value_info("x", onnx.TensorProto.FLOAT, (1, 1, 4, 4))],
        [
            make_tensor_value_info("y", onnx.TensorProto.FLOAT, (1, 1, 4, 4)),
            make_tensor_value_info("y2", onnx.TensorProto.FLOAT, (1, 1, 4, 4)),
        ],
    )

    func1 = make_function(
        HYPER_DOMAIN,
        "Foo1",
        ["x"],
        ["y", "y2"],
        [func2_node],
        [make_operatorsetid(HYPER_DOMAIN, 1), ONNXIFIER_OPSET],
    )

    func2 = make_function(
        HYPER_DOMAIN,
        "Foo2",
        ["x2"],
        ["y2", "y3"],
        [
            make_node("Relu", ["x2"], ["y"], name="relu1"),
            make_node("Relu", ["y"], ["y2"], name="relu2"),
            make_node("Relu", ["y2"], ["y3"], name="relu3"),
        ],
        [make_operatorsetid(HYPER_DOMAIN, 1), ONNXIFIER_OPSET],
    )

    model = make_model(
        g,
        opset_imports=[ONNXIFIER_OPSET, make_operatorsetid(HYPER_DOMAIN, 1)],
        functions=[func1, func2],
    )
    onnx.checker.check_model(model)
    return model


def test_export_module_with_2_levels(tmp_path):
    model = ModuleTop()
    with BytesIO() as f:
        export_hyper_onnx(
            model, (torch.randn(1, 1, 1, 1),), f, hiera=[ModuleLvl1, ModuleLvl2]
        )
        onnx_model = onnx.load_from_string(f.getvalue())
    onnx.checker.check_model(onnx_model, True)
    types = set(":".join(k.split(":")[:-1]) for k in OnnxGraph(onnx_model).functions)
    assert "ModuleLvl1" in types
    assert "ModuleLvl2" in types

    graph = OnnxGraph(onnx_model)
    passes = PassManager(
        ["export_functions"],
        configs={
            "export_functions": {"path": tmp_path},
        },
    )
    passes.optimize(graph, True)
    subgraphs = sorted(Path(tmp_path).rglob("*.onnx"))
    # 00.conv, 01.00, 01.01, 01.02, totally 4 parts
    assert len(subgraphs) == 4
    # ensure the subgraph is topologically sorted
    graph_verify = make_graph(
        [],
        "ver",
        graph.input,
        graph.output,
    )
    for g in subgraphs:
        subgraph = onnx.load_model(g, load_external_data=False)
        node = make_node(
            g.stem,
            [j.name for j in subgraph.graph.input],
            [j.name for j in subgraph.graph.output],
            name=g.stem,
            domain="TEST",
        )
        graph_verify.node.append(node)
    model_verify = make_model(
        graph_verify, opset_imports=[make_operatorsetid("TEST", 1), ONNXIFIER_OPSET]
    )
    onnx.checker.check_model(model_verify, True)


def test_export_hyber_model_with_same_io(tmp_path):
    onnx_model = build_hyber_onnx()
    graph = OnnxGraph(onnx_model)
    passes = PassManager(
        ["export_functions"],
        configs={
            "export_functions": {"path": tmp_path},
        },
    )
    passes.optimize(graph, True)
    subgraphs = sorted(Path(tmp_path).rglob("*.onnx"))
    # 00.conv, 01.00, 01.01, 01.02, totally 4 parts
    assert len(subgraphs) == 1


class ModulePlain(torch.nn.Module):
    def forward(self, x):
        return x * 2 + 1


class TopPlain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = ModulePlain()

    def forward(self, x):
        return self.body(x)


@pytest.mark.parametrize("dynamo", [False, True])
def test_export_function_dynamic_axes(dynamo):
    model = TopPlain().eval()
    with BytesIO() as f:
        export_hyper_onnx(
            model,
            (torch.randn(2, 3),),
            f,
            dynamo=dynamo,
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
            hiera=[ModulePlain],
        )
        onnx_model = onnx.load_from_string(f.getvalue())
    onnx.checker.check_model(onnx_model, True)
    # a module that declares no attribute leaves the call node without any
    node = next(n for n in onnx_model.graph.node if n.domain == "hyper")
    assert node.attribute == []
    for value in (onnx_model.graph.input[0], onnx_model.graph.output[0]):
        assert value.type.tensor_type.shape.dim[0].dim_param == "batch"


class ModuleWithAttributes(torch.nn.Module):
    """A hier module that declares attributes of every kind for its call site."""

    def forward(self, x):
        return x * 2 + 1

    def onnx_attributes(self):
        return {
            "count": 3,
            "scale": 0.5,
            "mode": "fast",
            "flag": True,
            "strides": [1, 2, 3],
            "weights": [0.25, 0.5],
            "names": ["a", "b"],
            "masks": [True, False],
            "dims": (8, 8),
            "tiles": np.int32(4),
            "eps": np.float32(0.25),
            "layout": np.str_("nhwc"),
        }


class TopWithAttributes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = ModuleWithAttributes()

    def forward(self, x):
        return self.body(x)


# what the call node carries: onnx hands strings back as bytes
NODE_ATTRIBUTES = {
    "count": 3,
    "scale": 0.5,
    "mode": b"fast",
    "flag": 1,
    "strides": [1, 2, 3],
    "weights": [0.25, 0.5],
    "names": [b"a", b"b"],
    "masks": [1, 0],
    "dims": [8, 8],
    "tiles": 4,
    "eps": 0.25,
    "layout": b"nhwc",
}


# (dynamo, opset): each exporter on the lowest opset it takes, and on 23.
# TorchScript reaches IR 8 and 11 that way (the parameters of its function
# are names only, then defaulted); a dynamo model has the exporter's own
# IR version, 10, either way.
EXPORTERS = [(False, 17), (False, 23), (True, 18), (True, 23)]


@pytest.mark.parametrize(("dynamo", "opset"), EXPORTERS)
def test_export_function_attributes(dynamo, opset):
    model = TopWithAttributes().eval()
    with BytesIO() as f:
        export_hyper_onnx(
            model,
            (torch.randn(2, 3),),
            f,
            opset_version=opset,
            dynamo=dynamo,
            hiera=[ModuleWithAttributes],
        )
        onnx_model = onnx.load_from_string(f.getvalue())
    onnx.checker.check_model(onnx_model, True)
    node = next(n for n in onnx_model.graph.node if n.domain == "hyper")
    values = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    assert values == NODE_ATTRIBUTES
    # the body ignores them: they are the function's own parameters, in
    # one of its two lists, defaulted to the call site where the IR can
    function = next(f for f in onnx_model.functions if f.name == node.op_type)
    if onnx_model.ir_version >= 9:
        assert function.attribute == []
        defaults = {
            a.name: helper.get_attribute_value(a) for a in function.attribute_proto
        }
        assert defaults == NODE_ATTRIBUTES
    else:
        assert set(function.attribute) == set(NODE_ATTRIBUTES)
        assert function.attribute_proto == []


def top_with_attributes(attributes: dict) -> TopWithAttributes:
    """A top whose hier module declares exactly ``attributes``."""
    body = ModuleWithAttributes()
    body.onnx_attributes = lambda: attributes
    top = TopWithAttributes()
    top.body = body
    return top


def export(model, **kwargs) -> None:
    """Export a two-level model for its hier module alone."""
    export_hyper_onnx(
        model.eval(),
        (torch.randn(2, 3),),
        BytesIO(),
        opset_version=18,
        hiera=[type(model.body)],
        **kwargs,
    )


@pytest.mark.parametrize("dynamo", [False, True])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("scale", None),
        ("bias", torch.ones(2)),
        ("stride", 1 << 63),
        ("dims", []),
        ("mix", [1, 2.5]),
        ("text", ["a", 1]),
        ("table", [[1, 2], [3, 4]]),
    ],
)
def test_export_function_rejects_attribute(dynamo, name, value):
    with pytest.raises(TypeError, match=f"'{name}' of ModuleWithAttributes"):
        export(top_with_attributes({name: value}), dynamo=dynamo)


@pytest.mark.parametrize("dynamo", [False, True])
def test_export_function_rejects_attribute_name(dynamo):
    with pytest.raises(TypeError, match="onnx attribute 1 of ModuleWithAttributes"):
        export(top_with_attributes({1: "a"}), dynamo=dynamo)


@pytest.mark.parametrize("dynamo", [False, True])
def test_export_function_rejects_uncallable_attributes(dynamo):
    body = ModuleWithAttributes()
    body.onnx_attributes = {"stride": 2}
    top = TopWithAttributes()
    top.body = body
    with pytest.raises(
        TypeError, match="onnx_attributes of ModuleWithAttributes is a method"
    ):
        export(top, dynamo=dynamo)


@pytest.mark.parametrize("dynamo", [False, True])
def test_rejected_attribute_leaves_the_model_intact(dynamo):
    model = top_with_attributes({"scale": None})
    with pytest.raises(TypeError):
        export(model, dynamo=dynamo)
    # the hooks of the export are gone, and the model forwards on its own
    assert not model.body._forward_hooks
    model(torch.randn(2, 3))


@pytest.mark.parametrize("dynamo", [False, True])
def test_hook_failure_is_never_suppressed(monkeypatch, dynamo):
    """A hook failing after the spec is recorded still fails the export:
    the tracing pass suppresses hook errors, and the retry forward would
    skip a recorded spec, so the error must be kept and re-raised."""

    def failing(spec):
        _get_output_names(spec)
        raise RuntimeError("a hook fails after recording")

    monkeypatch.setattr(hyper_export, "_get_output_names", failing)
    model = TopPlain()
    with pytest.raises(RuntimeError, match="a hook fails after recording"):
        export_hyper_onnx(
            model.eval(),
            (torch.randn(2, 3),),
            BytesIO(),
            dynamo=dynamo,
            hiera=[ModulePlain],
        )
    assert not model.body._forward_hooks


class MidWithAttributes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = ModuleWithAttributes()

    def forward(self, x):
        return self.body(x)


class TopNested(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mid = MidWithAttributes()

    def forward(self, x):
        return self.mid(x)


@pytest.mark.parametrize("dynamo", [False, True])
def test_export_nested_function_attributes(dynamo):
    with BytesIO() as f:
        export_hyper_onnx(
            TopNested().eval(),
            (torch.randn(2, 3),),
            f,
            opset_version=18,
            dynamo=dynamo,
            hiera=[MidWithAttributes, ModuleWithAttributes],
        )
        onnx_model = onnx.load_from_string(f.getvalue())
    onnx.checker.check_model(onnx_model, True)
    # the call sits in the body of the function of the module around it
    calls = [
        n
        for func in onnx_model.functions
        for n in func.node
        if n.op_type.startswith("ModuleWithAttributes")
    ]
    assert len(calls) == 1
    values = {a.name: helper.get_attribute_value(a) for a in calls[0].attribute}
    assert values == NODE_ATTRIBUTES


@pytest.mark.parametrize(
    ("value", "normalized"),
    [
        (3, 3),
        (True, 1),
        (np.int32(4), 4),
        (2**62, 2**62),
        (2.5, 2.5),
        (np.float32(0.25), 0.25),
        ("fast", "fast"),
        (np.str_("z"), "z"),
        ((8, 8), [8, 8]),
        ([True, False], [1, 0]),
        ([np.str_("a")], ["a"]),
    ],
)
def test_normalize_attributes(value, normalized):
    assert normalize_attributes({"k": value}, "M") == {"k": normalized}


@pytest.mark.parametrize(
    "value",
    [None, torch.ones(2), 1 << 63, [], [1, 2.5], ["a", 1], [[1, 2]], b"ab"],
)
def test_normalize_attributes_rejects_value(value):
    with pytest.raises(TypeError, match="'k' of M"):
        normalize_attributes({"k": value}, "M")


def test_normalize_attributes_rejects_the_rest():
    assert normalize_attributes(None) == {}
    with pytest.raises(TypeError, match="onnx attribute 1 of M: its name is int"):
        normalize_attributes({1: "a"}, "M")
    with pytest.raises(TypeError, match="onnx_attributes of M returns a dict"):
        normalize_attributes(["stride"], "M")
