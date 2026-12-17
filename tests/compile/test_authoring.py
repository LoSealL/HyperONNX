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

import json
from typing import TYPE_CHECKING

import onnx
import pytest
import torch

from hyperonnx import export_hyper_onnx
from hyperonnx.compile.testing import replay

if TYPE_CHECKING:
    import triton
    import triton.language as tl

if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)
if not TYPE_CHECKING:
    triton = pytest.importorskip("triton", reason="Triton is not available")
    tl = pytest.importorskip("triton.language", reason="Triton is not available")


@triton.jit
def _gelu_kernel(x_ptr, scale_ptr, y_ptr, NUM: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + i, mask=i < NUM, other=0.0).to(tl.float32)
    y = (
        0.5
        * x
        * (1.0 + tl.erf(x * 0.7071067811865476))
        * tl.load(scale_ptr).to(tl.float32)
    )
    tl.store(y_ptr + i, y.to(tl.float16), mask=i < NUM)


class ScaledLinear(torch.nn.Module):
    """gelu(x) * scale followed by a Linear: one Triton kernel, one GEMM."""

    def __init__(self, scale=0.5):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale, dtype=torch.float16))
        self.linear = torch.nn.Linear(64, 32).half()

    def forward(self, x):
        return self.linear(torch.nn.functional.gelu(x) * self.scale)


def _gelu_gemm(b, module, x, bias):
    scale = b.const(module.scale)
    y = torch.empty_like(x)
    b.launch(
        _gelu_kernel,
        (triton.cdiv(x.numel(), 256),),
        x,
        scale,
        y,
        NUM=x.numel(),
        BLOCK=256,
    )
    weight = b.const(module.linear.weight.t())
    out = torch.empty(x.shape[0], weight.shape[1], device=x.device, dtype=x.dtype)
    b.addmm(bias, y, weight, out)
    b.set_outputs(out)


def _author(b, module, x):
    _gelu_gemm(b, module, x, b.const(module.linear.bias))


class AuthoredModule(ScaledLinear):
    """Same module, the author discovered through ``author_kernel_bundle``."""

    author_kernel_bundle = staticmethod(_author)


@pytest.mark.parametrize(
    "module_cls", [ScaledLinear, AuthoredModule], ids=["mapping", "attribute"]
)
def test_export_authored_kernel_bundle(tmp_path, module_cls):
    module = module_cls().cuda().eval()
    x = torch.randn(8, 64, device="cuda", dtype=torch.float16)
    export_hyper_onnx(
        module,
        (x,),
        tmp_path / "module_dut.onnx",
        compile_hier=[module_cls],
        external_directory=tmp_path,
        authors={ScaledLinear: _author},
    )
    bundle = tmp_path / f"{module_cls.__name__}_0.kernels"
    manifest = json.loads((bundle / "manifest.json").read_text())

    assert manifest["schema_version"] == 2
    assert manifest["module"]["type_name"] == f"{module_cls.__name__}:0"
    assert manifest["io"]["inputs"] == [
        {"name": "x", "dtype": "float16", "shape": [8, 64], "buffer_id": 0}
    ]
    assert manifest["io"]["outputs"][0]["buffer_id"] > 0
    steps = manifest["pipeline"][0]["steps"]
    assert [step["type"] for step in steps] == ["triton_kernel", "extern_kernel"]
    kernel, gemm = steps
    assert kernel["kernel"] == "_gelu_kernel" and kernel["launch"]["captured_grid"] == [
        2,
        1,
        1,
    ]
    assert kernel["launch"]["num_scratch_args"] == 2
    assert [a["kind"] for a in kernel["args"]] == ["tensor", "tensor", "tensor"]
    assert (bundle / kernel["cubin"]).is_file()
    assert gemm["kernel"] == "extern_kernels.addmm"
    assert gemm["output"]["direction"] == "out" and gemm["dtype"] == "float16"
    parameters = [b for b in manifest["buffers"] if b["kind"] == "parameter"]
    assert len(parameters) == 3
    assert all((bundle / b["file"]).is_file() for b in parameters)
    # every name the steps reference is tabulated with its layout
    table = manifest["pipeline"][0]["buffers"]
    for step in steps:
        for arg in step["args"]:
            assert (
                arg["name"] in table
                and table[arg["name"]]["buffer_id"] == arg["buffer_id"]
            )

    output = replay(bundle, [x])
    assert torch.allclose(output, module(x), atol=1e-3)


class BiasedLinear(ScaledLinear):
    """gelu(x) * scale followed by a Linear whose bias is an input."""

    def forward(self, x, bias):
        return torch.nn.functional.linear(
            torch.nn.functional.gelu(x) * self.scale, self.linear.weight, bias
        )


class ConstantFed(torch.nn.Module):
    """Feeds the bundled module a compile-time constant for one of its inputs."""

    def __init__(self):
        super().__init__()
        self.inner = BiasedLinear()

    def forward(self, x):
        return self.inner(x, torch.zeros_like(x[:, :32]))


def test_constant_input_stays_on_bundled_node(tmp_path):
    module = ConstantFed().cuda().eval()
    x = torch.randn(8, 64, device="cuda", dtype=torch.float16)
    export_hyper_onnx(
        module,
        (x,),
        tmp_path / "constant_dut.onnx",
        compile_hier=[BiasedLinear],
        external_directory=tmp_path,
        authors={BiasedLinear: _gelu_gemm},
    )
    manifest = json.loads(
        (tmp_path / "BiasedLinear_1.kernels" / "manifest.json").read_text()
    )
    model = onnx.load(tmp_path / "constant_dut.onnx", load_external_data=False)
    node = next(
        n for n in model.graph.node if n.op_type == manifest["module"]["type_name"]
    )
    # the plugin is fed what its manifest lists: the constant must not be
    # folded into the function body, or the node would lose an input
    assert len(node.input) == len(manifest["io"]["inputs"]) == 2
    assert any(
        n.op_type == "Constant" and n.output[0] in node.input for n in model.graph.node
    )
