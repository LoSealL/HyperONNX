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
# pyright: reportMissingImports=none

import copy
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from onnxifier.logger import info
from onnxifier.utils import legalize_path_name
from torch import Tensor
from torch.nn import Module

from .bundle import _SCHEMA_VERSION
from .typing import BufferEntry, KernelArgDescriptor, KernelBundleManifest

_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
}

_SCALAR_DTYPES = {
    "i1": "int32",
    "i8": "int32",
    "i16": "int32",
    "i32": "int32",
    "i64": "int64",
    "u8": "int32",
    "u16": "int32",
    "u32": "int64",
    "u64": "int64",
    "fp32": "float32",
}
"""Triton scalar signature -> the manifest's scalar dtype (the replay side pushes
int32/int64/float32 only)."""


@dataclass
class _Buffer:
    """One device buffer of the bundle: the flat ``buffers[]`` registry entry."""

    id: int
    kind: str
    dtype: str
    shape: list[int]
    stride: list[int]
    name: str
    data: bytes | None = None  # parameters only, dumped to ``buffer_NNNN.bin``


def _dtype_name(dtype: torch.dtype) -> str:
    try:
        return _DTYPE_NAMES[dtype]
    except KeyError:
        raise ValueError(f"unsupported buffer dtype {dtype}") from None


def _span(shape: list[int], stride: list[int]) -> int:
    return sum((s - 1) * st for s, st in zip(shape, stride)) + 1


def _is_contiguous(shape: list[int], stride: list[int]) -> bool:
    acc = 1
    for s, st in zip(reversed(shape), reversed(stride)):
        if s != 1 and st != acc:
            return False
        acc *= s
    return True


def _tensors(obj: Any) -> list[Tensor]:
    """Flatten a (possibly nested) container of tensors, in order."""
    if isinstance(obj, Tensor):
        return [obj]
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _tensors(v)]
    if isinstance(obj, (list, tuple)):
        return [t for v in obj for t in _tensors(v)]
    return []


class KernelBundleAuthor:
    """Records a module's kernel pipeline by hand.

    ``compile_hier`` normally captures a module's kernels by running it under
    ``torch.compile`` and recording what inductor launched. A module whose
    kernels are hand-written authors its pipeline instead: the authoring
    function launches Triton kernels (:meth:`launch`) and cuBLAS GEMMs
    (:meth:`mm` / :meth:`addmm`) through this recorder, and every launch lands
    in the bundle's ``pipeline`` as one step with its cubin, grid and runtime
    arguments — the same manifest schema the capture path writes, so the replay
    plugin and :func:`.testing.replay` treat it like any other bundle.

    The module's forward arguments are the bundle inputs; :meth:`set_outputs`
    marks the returned tensors as the bundle outputs; everything else a launch
    touches is an intermediate, except tensors registered with :meth:`const`,
    which are dumped as parameter buffers.

    Static shapes only: the recorded grid and arguments are replayed verbatim.
    """

    def __init__(self, module: Module, args: tuple, kwargs: dict | None = None) -> None:
        self.module = module
        self.buffers: list[_Buffer] = []
        self.steps: list[dict] = []
        self.layouts: dict[str, dict] = {}
        self._by_ptr: dict[int, _Buffer] = {}
        self._view_names: dict[tuple, str] = {}
        self._cubins: list[tuple[str, bytes]] = []
        self._io_inputs: list[dict] = []
        self._io_outputs: list[dict] = []
        # Every registered tensor stays referenced for the recorder's life:
        # a freed one has its storage recycled by the caching allocator, and
        # a later tensor landing on the same address would alias its buffer.
        self._keep: list[Tensor] = []
        for i, (name, tensor) in enumerate(_input_tensors(module, args, kwargs or {})):
            # Positional ``input_i`` like the capture path: the torch replay
            # binds its input list by that index.
            buf = self._register(tensor, "input", f"input_{i}")
            self._layout(buf, tensor)
            self._io_inputs.append(_io_entry(name, tensor, buf.id))

    # --- recording ---------------------------------------------------------

    def const(self, tensor: Tensor, name: str | None = None) -> Tensor:
        """Register ``tensor`` as a constant of the bundle and return it contiguous.

        Weights a kernel reads must go through here: a tensor that is neither
        a forward argument nor registered is recorded as an intermediate, which
        nothing writes at replay.
        """
        t = tensor.detach().contiguous()
        self._keep.append(t)
        buf = self._register(t, "parameter", name)
        if buf.kind != "parameter":
            raise ValueError(
                f"constant {name or 'tensor'} aliases an existing {buf.kind}"
            )
        if buf.data is None:
            buf.data = t.cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        self._layout(buf, t)
        return t

    def launch(
        self,
        kernel: Any,
        grid: tuple[int, ...] | Any,
        *args: Any,
        num_warps: int = 4,
        num_stages: int | None = None,
        **constexprs: Any,
    ) -> Any:
        """Launch a ``@triton.jit`` kernel once and record it as a step.

        ``grid`` is a concrete tuple or a callable of the kernel's argument
        names (Triton's ``lambda meta:`` form). Scalars passed positionally
        become runtime arguments; constexprs are passed by keyword, as in a
        plain launch. Returns the compiled kernel.
        """
        if callable(grid):
            names = list(inspect.signature(kernel.fn).parameters)
            meta = {**dict(zip(names, args)), **constexprs}
            grid = grid(meta)
        grid = tuple(
            int(g) for g in (grid if isinstance(grid, (tuple, list)) else (grid,))
        )
        grid = tuple(grid) + (1,) * (3 - len(grid))
        options = {"num_stages": num_stages} if num_stages is not None else {}
        compiled = kernel[grid](*args, num_warps=num_warps, **options, **constexprs)
        if compiled is None:
            raise RuntimeError(f"warmup compile of {kernel} returned no kernel")
        meta = compiled.metadata
        n_scratch = 0
        for attr in ("global_scratch_size", "profile_scratch_size"):
            if not hasattr(meta, attr):
                continue
            if getattr(meta, attr) > 0:
                raise NotImplementedError(
                    f"{meta.name} needs {attr}; scratch buffers are not replayable"
                )
            n_scratch += 1  # the parameter slot exists even when unused
        signature = dict(compiled.src.signature)
        values = iter(args)
        step_args: list[KernelArgDescriptor] = []
        for type_name in signature.values():
            if type_name == "constexpr":
                continue
            value = next(values)
            if isinstance(value, Tensor):
                step_args.append(self._tensor_arg(value))
            elif type_name in _SCALAR_DTYPES:
                step_args.append({
                    "kind": "scalar",
                    "dtype": _SCALAR_DTYPES[type_name],
                    "value": value,
                })
            else:
                raise NotImplementedError(
                    f"unsupported runtime argument type {type_name}"
                )
        cubin = compiled.asm["cubin"]
        cubin_file = f"kernel_{len(self._cubins):04d}.cubin"
        self._cubins.append((cubin_file, cubin))
        arch = str(getattr(meta, "arch", "") or "")
        self.steps.append({
            "type": "triton_kernel",
            "kernel": meta.name,
            "cubin": cubin_file,
            "device_target": {
                "backend": "cuda",
                "arch": int(arch.removeprefix("sm")),
                "warp_size": 32,
            },
            "launch": {
                "num_warps": int(meta.num_warps),
                "num_ctas": int(getattr(meta, "num_ctas", 1)),
                "shared_mem_bytes": int(meta.shared),
                "num_regs": int(getattr(compiled, "n_regs", 0) or 0),
                "grid_expr": None,
                "captured_grid": list(grid),
                "num_scratch_args": n_scratch,
            },
            "args": step_args,
        })
        return compiled

    def mm(self, a: Tensor, b: Tensor, out: Tensor) -> Tensor:
        """Record ``out = a @ b`` as a cuBLAS step and run it."""
        _check_out(out, a, b)
        torch.mm(a, b, out=out)
        self._extern("mm", [a, b], out, [])
        return out

    def addmm(self, bias: Tensor, a: Tensor, b: Tensor, out: Tensor) -> Tensor:
        """Record ``out = bias + a @ b`` (row-vector bias) as a cuBLASLt step."""
        _check_out(out, a, b)
        torch.addmm(bias, a, b, out=out)
        self._extern("addmm", [bias, a, b], out, ["alpha=1.0", "beta=1.0"])
        return out

    def set_outputs(self, *outputs: Any) -> None:
        """Declare the module's outputs (tensors, or nested containers of them)."""
        tensors = _tensors(outputs)
        if not tensors:
            raise ValueError("a kernel bundle needs at least one tensor output")
        for i, t in enumerate(tensors):
            buf = self._register(t, "intermediate")
            if buf.kind != "intermediate":
                raise ValueError(f"output {i} aliases an existing {buf.kind}")
            buf.kind = "output"
            self._layout(buf, t)
            name = "output" if len(tensors) == 1 else f"output_{i}"
            self._io_outputs.append(_io_entry(name, t, buf.id))

    # --- serialization -----------------------------------------------------

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def write(self, directory: str | Path, type_name: str, module_meta: dict) -> Path:
        """Write the ``<type_name>.kernels`` bundle under ``directory``.

        Args:
            directory: parent directory (the export's ``external_directory``).
            type_name: the module spec's type name (e.g. ``"Attention:0"``).
            module_meta: provenance (``type_name``, ``python_class``,
                ``torch_version``, ...), serialized as the manifest's ``module``.

        Returns:
            The path of the bundle directory.
        """
        bundle_dir = Path(directory) / legalize_path_name(f"{type_name}.kernels")
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for cubin_file, cubin in self._cubins:
            (bundle_dir / cubin_file).write_bytes(cubin)
        output_ids = {entry["buffer_id"] for entry in self._io_outputs}
        steps = copy.deepcopy(self.steps)
        for step in steps:
            if step["type"] != "triton_kernel":
                continue
            written = [
                a
                for a in step["args"]
                if a.get("kind") == "tensor" and a["buffer_id"] in output_ids
            ]
            for a in written:
                a["direction"] = "out"
            if written:
                step["output"] = {
                    "name": written[0]["name"],
                    "buffer_id": written[0]["buffer_id"],
                }
        buffers: list[BufferEntry] = []
        for buf in self.buffers:
            entry: BufferEntry = {
                "id": buf.id,
                "kind": buf.kind,
                "dtype": buf.dtype,
                "shape": list(buf.shape),
                "name": buf.name,
            }
            if not _is_contiguous(buf.shape, buf.stride):
                entry["stride"] = list(buf.stride)
            if buf.kind == "parameter":
                entry["file"] = f"buffer_{buf.id:04d}.bin"
                (bundle_dir / entry["file"]).write_bytes(buf.data or b"")
            buffers.append(entry)
        manifest = KernelBundleManifest(
            schema_version=_SCHEMA_VERSION,
            module=module_meta,
            io={"inputs": self._io_inputs, "outputs": self._io_outputs},
            buffers=buffers,
            pipeline=[{"graph": type_name, "buffers": self.layouts, "steps": steps}],
        )
        (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        info(f"wrote kernel bundle: {bundle_dir} ({len(steps)} steps)")
        return bundle_dir

    # --- internals ---------------------------------------------------------

    def _register(self, tensor: Tensor, kind: str, name: str | None = None) -> _Buffer:
        ptr = tensor.data_ptr()
        buf = self._by_ptr.get(ptr)
        if buf is not None:
            return buf
        if not tensor.is_cuda:
            raise ValueError("kernel bundles hold device tensors only")
        if tensor.storage_offset() != 0:
            raise ValueError(
                "a view with a storage offset cannot be replayed: pass the whole "
                "buffer and index inside the kernel"
            )
        buf = _Buffer(
            id=len(self.buffers),
            kind=kind,
            dtype=_dtype_name(tensor.dtype),
            shape=list(tensor.shape),
            stride=list(tensor.stride()),
            name=name or f"buf{len(self.buffers)}",
        )
        self.buffers.append(buf)
        self._by_ptr[ptr] = buf
        self._keep.append(tensor)
        return buf

    def _layout(self, buf: _Buffer, tensor: Tensor) -> str:
        """Name ``tensor``'s view of ``buf`` and tabulate it (extern steps and the
        torch replay resolve an operand's layout by this name)."""
        shape, stride = list(tensor.shape), list(tensor.stride())
        if shape == buf.shape and stride == buf.stride:
            name = buf.name
        else:
            key = (buf.id, tuple(shape), tuple(stride))
            name = (
                self._view_names.get(key) or f"{buf.name}_view{len(self._view_names)}"
            )
            self._view_names[key] = name
            if _span(shape, stride) > _span(buf.shape, buf.stride):
                # A later, larger tenant of the same storage: replay must
                # allocate for the widest use.
                buf.shape = [_span(shape, stride)]
                buf.stride = [1]
        self.layouts.setdefault(
            name,
            {
                "shape": shape,
                "stride": stride,
                "dtype": buf.dtype,
                "kind": buf.kind,
                "buffer_id": buf.id,
            },
        )
        return name

    def _tensor_arg(self, tensor: Tensor) -> KernelArgDescriptor:
        buf = self._register(tensor, "intermediate")
        return {
            "kind": "tensor",
            "buffer_id": buf.id,
            "name": self._layout(buf, tensor),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
        }

    def _extern(
        self, op: str, tensors: list[Tensor], out: Tensor, kwargs: list[str]
    ) -> None:
        out_arg = self._tensor_arg(out)
        buf = self._register(out, "intermediate")
        self.steps.append({
            "type": "extern_kernel",
            "kernel": f"extern_kernels.{op}",
            "args": [self._tensor_arg(t) for t in tensors],
            "output": {**out_arg, "direction": "out"},
            "kwargs": kwargs,
            "shape": list(out.shape),
            "stride": list(out.stride()),
            "dtype": buf.dtype,
        })


def _check_out(out: Tensor, a: Tensor, b: Tensor) -> None:
    """``out=`` must be the result shape: torch would silently resize (and
    re-allocate) a mismatching tensor, leaving the bundle with a stale buffer."""
    if tuple(out.shape) != (a.shape[0], b.shape[1]):
        raise ValueError(
            f"GEMM output {tuple(out.shape)} is not {(a.shape[0], b.shape[1])}"
        )


def _input_tensors(
    module: Module, args: tuple, kwargs: dict
) -> list[tuple[str, Tensor]]:
    """Forward arguments as ``(parameter name, tensor)``, declaration order."""
    params = list(inspect.signature(module.forward).parameters.values())
    if params and params[0].name == "self":
        params = params[1:]
    named: list[tuple[str, Tensor]] = []
    for arg, param in zip(args, params):
        named.extend((param.name, t) for t in _tensors(arg))
    covered = {p.name for p in params[: len(args)]}
    for param in params[len(args) :]:
        if param.name in covered or param.name not in kwargs:
            continue
        named.extend((param.name, t) for t in _tensors(kwargs[param.name]))
    return named


def _io_entry(name: str, tensor: Tensor, buffer_id: int) -> dict:
    return {
        "name": name,
        "dtype": _dtype_name(tensor.dtype),
        "shape": list(tensor.shape),
        "buffer_id": buffer_id,
    }
