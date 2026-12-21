"""
Copyright (C) 2025-2026 The HYPERONNX Authors.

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

import ast
import os
from collections.abc import Callable, Collection, Container, Mapping, Sequence
from contextlib import suppress
from inspect import signature
from io import BytesIO
from logging import Logger
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import onnx
import torch
from onnxifier import ONNXIFIER_OPSET, OnnxGraph, PassManager
from onnxifier.logger import nest
from onnxifier.utils import chdir, legalize_path_name
from torch import Tensor
from torch.nn import Module

from .compile.bundle import write_kernel_bundle
from .compile.capture import (
    LaunchTraceSink,
    attach_grid_exprs,
    capture_compiled_kernels,
    capture_launch_trace,
    capture_wrapper_lines,
)
from .compile.handwritten_kernel import HandwrittenKernelBuilder
from .compile.inductor import config, triton_version
from .exporter import replace_with_duck_module
from .exporter.utils import detach_module_outputs, plain_tensor_container
from .function_rewriter import (
    ComposeNodesToFunctionsRewriter,
    ComposeOnnxAsFunctionRewriter,
    FuseConstantsToFunctionRewriter,
)
from .torch_export import torch_export_handle_lower_version
from .typing import (
    AnyTensor,
    AttributeValue,
    ExportStatus,
    HookCallback,
    ModuleSpec,
    default_module_spec,
    normalize_attributes,
)
from .utils import HYPER_DOMAIN, OPTIMIZER_PASSES


def _get_input_names(spec: ModuleSpec) -> list[str]:
    names: list[str] = []
    params = spec["signature"].parameters

    def _arg_to_name(name: str, args):
        # WA: filter out None
        plain_arg = [x for x in args if x is not None]
        if len(plain_arg) > 1:
            names.extend([f"{name.lower()}_{i}" for i in range(len(plain_arg))])
        elif len(plain_arg) > 0:
            names.append(name.lower())

    for arg, param in zip(spec["args"], params):
        plain_arg = plain_tensor_container(arg)
        _arg_to_name(param, plain_arg)
    if kwargs := spec.get("kwargs"):
        for param in [p for p in params if p in kwargs]:
            plain_arg = plain_tensor_container(kwargs[param])
            _arg_to_name(param, plain_arg)
    return names


def _get_output_names(spec: ModuleSpec) -> None | list[str]:
    output = spec.get("output")
    if output is None:
        return None

    def _extract_names_from_dict(out_dict: dict) -> list[str]:
        names: list[str] = []
        for key, value in out_dict.items():
            if isinstance(value, dict):
                names.extend(_extract_names_from_dict(value))
                continue
            plain_value = plain_tensor_container(value)
            # WA: filter out None and False
            plain_value = [
                x for x in plain_value if x.ndim != 0 or x.item() is not False
            ]
            if len(plain_value) > 1:
                names.extend([f"{key}_{i:02d}" for i, _ in enumerate(plain_value)])
            elif len(plain_value) > 0:
                names.append(key)
        return names

    if isinstance(output, dict):
        return _extract_names_from_dict(output)
    else:
        return _extract_names_from_dict({spec["name"]: output})


def _module_attributes(module: Module) -> dict[str, AttributeValue] | None:
    """The attributes a module declares for its call site
    (``onnx_attributes``), or None if it declares none."""
    declared: Callable[[], Mapping[str, object]] | None = getattr(
        module, "onnx_attributes", None
    )
    if declared is None:
        return None
    if not callable(declared):
        raise TypeError(
            f"onnx_attributes of {type(module).__name__} is a method, "
            f"not a {type(declared).__name__}"
        )
    return normalize_attributes(declared(), type(module).__name__)


def make_hierarchical_hook(
    hiera: Container[type[Module]], module_spec: dict[Module, ModuleSpec], index: int
) -> HookCallback:
    """Make a forward hook to record spec of modules in `hiera`.

    Args:
        hiera (Container[Module]): The container of modules to be recorded.
        module_spec (Dict[Module, ModuleSpec]): The dictionary to store the spec of
            modules.
        index (int): An unique index of enumerated modules

    Returns:
        HookCallback: The forward hook function.
    """

    def _hook(
        module: Module,
        args: tuple[Tensor],
        kwargs: dict[str, AnyTensor],
        output: AnyTensor,
    ) -> None:
        spec = module_spec[module]
        if type(module) in hiera and spec["status"] == ExportStatus.INITED:
            spec["type_name"] = f"{type(module).__name__}:{index}"
            spec["signature"] = signature(module.forward)
            spec["args"] = args
            spec["kwargs"] = kwargs
            spec["output"] = detach_module_outputs(output, spec)
            spec["status"] = ExportStatus.FORWARDED
            spec["input_names"] = _get_input_names(spec)
            spec["output_names"] = _get_output_names(spec) or []
            if (attributes := _module_attributes(module)) is not None:
                spec["attributes"] = attributes
        elif spec["status"] == ExportStatus.FORWARDED:
            spec["loops"] += 1
            spec["loop_outputs"].append(detach_module_outputs(output, spec))
        return

    return _hook


def trace_module_spec(
    model: Module,
    input_args: tuple,
    kwargs: dict[str, AnyTensor] | None,
    opset_version: int,
    hiera: Container[type[Module]],
    module_spec: dict[Module, ModuleSpec],
    dynamo: bool = False,
) -> dict[Module, ModuleSpec]:
    """Register forward hooks to modules in the `hiera` and record forward
    information to `module_spec`.

    Args:
        model (Module): the model to be traced (exported).
        input_args (tuple): a tuple of input args to the model.
        kwargs (Optional[Dict[str, AnyTensor]]): a dictionary of input kwargs to the
            model.
        hiera (Container[Module]): a container of modules to be recorded.
        module_spec (Dict[Module, ModuleSpec]): a dictionary to store the spec of
            modules.
        dynamo: Use dynamo to export the model. Defaults to False.
    """
    failures: list[Exception] = []  # what a hook could not record

    def recording(hook: HookCallback) -> HookCallback:
        """A hook whose error is kept: the tracing pass below suppresses
        whatever it raises, and it must reach the caller all the same."""

        def _hook(*args, **kwargs):
            try:
                return hook(*args, **kwargs)
            except Exception as ex:
                failures.append(ex)
                raise

        return _hook

    for i, (name, child) in enumerate(model.named_modules()):
        hook = make_hierarchical_hook(hiera, module_spec, i)
        if type(child) in hiera:
            handle = child.register_forward_hook(recording(hook), with_kwargs=True)
            module_spec[child]["name"] = name or "main"  # avoid empty name
            module_spec[child]["handle"] = handle
    if kwargs is None:
        kwargs = {}
    kwargs = kwargs.copy()
    if input_args and isinstance(input_args[-1], dict):
        kwargs.update(input_args[-1])
        input_args = input_args[:-1]
    # To treat some special codes that it differs logic of the original forward
    # from the one in exporting. For example:
    # ```python
    # if torch.jit.is_tracing():
    #    forward1(...)
    # else:
    #    forward2(...)
    # ```
    # We have to fill module spec with the same logic in tracing.
    export_ok = None
    try:
        with TemporaryDirectory() as tmpdir, suppress(Exception):
            torch_export_handle_lower_version(
                model,
                input_args,
                tmpdir + "/_trace.onnx",
                kwargs=kwargs,
                opset_version=opset_version,
                # currently dynamo exporting can be run more than once
                dynamo=False,
                external_data=False,
            )
            export_ok = Path(tmpdir + "/_trace.onnx").exists()
        if failures:
            # a hook's error is no tracer's: the pass above suppresses it,
            # and it would come back on every forward of the model
            raise failures[0]
        if not export_ok:
            # fallback to call model directly, leave `_` to debug
            _ = model(*input_args, **kwargs)
    finally:
        # a hook may fail the forward (an attribute it cannot take): the
        # model must not keep the hooks of an export that did not finish
        for spec in module_spec.values():
            if "handle" in spec:
                spec["handle"].remove()
                spec.pop("handle")
    return module_spec


def _export_hiera(
    opset_version: int,
    dynamo: bool,
    external_data: bool,
    do_optimization: bool,
    fold_nodes_to_functions: bool,
    fuse_constants_to_function: bool,
    external_directory: str | PathLike | None,
    module_spec: dict[Module, ModuleSpec],
    hiera: Collection[type[Module]],
    logger: Logger,
    bundled_types: Collection[str] = (),
):
    def _get_sub_spec(module: Module, spec: dict[Module, ModuleSpec]):
        child_spec: dict[Module, ModuleSpec] = default_module_spec()
        for child in module.modules():
            if child in spec:
                child_spec[child] = spec[child]
        return child_spec

    def _job(module: Module, spec: ModuleSpec):
        with BytesIO() as modelbytes:
            spec["status"] = ExportStatus.IN_EXPORTING
            child_spec = _get_sub_spec(module, module_spec)
            module_input_names = spec["input_names"]
            module_output_names = spec["output_names"]
            model_path: BytesIO | Path = modelbytes
            if external_data and external_directory:
                model_name = legalize_path_name(f"{spec['type_name']}.onnx")
                model_path = Path(external_directory) / model_name
            export_hyper_onnx(
                module,
                spec["args"],
                model_path,  # type: ignore
                kwargs=spec.get("kwargs"),
                input_names=module_input_names,
                output_names=module_output_names,
                opset_version=opset_version,
                dynamo=dynamo,
                external_data=external_data,
                hiera=hiera,
                module_spec=child_spec,
                do_optimization=do_optimization,
                fold_nodes_to_functions=fold_nodes_to_functions,
                fuse_constants_to_function=fuse_constants_to_function,
                external_directory=external_directory,
                bundled_types=bundled_types,
            )
            # update since child_spec may be updated
            module_spec.update(child_spec)
            if isinstance(model_path, Path):
                onnx_model = onnx.load_model(model_path, load_external_data=False)
            else:
                onnx_model = onnx.load_model_from_string(model_path.getvalue())
        # WA[torch ~2.5]: jit trace for some of modules may offer wrong inputs, hence
        # they won't follow input_names perfectly. We should replace this strict logic
        # by comparing the number of inputs.
        unused_inputs = set(module_input_names).difference([
            i.name for i in onnx_model.graph.input
        ])
        if len(unused_inputs) != len(module_input_names) - len(onnx_model.graph.input):
            # Do not assign it, let fallback logic in `ComposeOnnxAsFunctionRewriter`
            # to determine unused inputs automatically (but unsafe).
            unused_inputs.clear()
        unused_outputs = ()
        if module_output_names:
            unused_outputs = set(module_output_names).difference([
                i.name for i in onnx_model.graph.output
            ])
        base_dir = None
        if isinstance(model_path, Path):
            base_dir = model_path.parent.as_posix()
        graph = OnnxGraph(onnx_model, base_dir=base_dir)
        # ONNX >= 1.24 requires an explicit base_dir when reading external
        # tensors; ONNXifier passes call to_array() without one. Restore the
        # tensors before the passes and let save() externalize them again.
        graph.restore_tensors_from_external()
        passes = ("initializer_to_constant",)
        if do_optimization:
            passes = OPTIMIZER_PASSES + passes
        with chdir(external_directory):
            graph = PassManager(passes).optimize(graph, strict=False)

        if external_directory:
            external_path = Path(external_directory) / f"{spec['type_name']}.onnx"
            external_path = legalize_path_name(external_path)
            logger.info(f"Saving {type(module)} to {external_path}")
            graph.save(
                external_path,
                save_as_external_data=external_data,
                check=False,
            )
            onnx_model = external_path.resolve()
        else:
            onnx_model = graph.model

        spec["unused_inputs"] = tuple(unused_inputs)
        spec["unused_outputs"] = tuple(unused_outputs)
        spec["onnx"] = onnx_model
        spec["status"] = ExportStatus.EXPORTED

    for i, (module, spec) in enumerate(module_spec.items()):
        if spec["status"] != ExportStatus.FORWARDED:
            # This function could be called recursively, no need to export same
            # function twice.
            continue
        # TODO: map to a threadpool
        _job(module, spec)


def _module_meta(module: Module, type_name: str) -> dict:
    return {
        "type_name": type_name,
        "python_class": f"{type(module).__module__}.{type(module).__qualname__}",
        "torch_version": torch.__version__,
        "triton_version": triton_version(),
    }


def _write_handwritten_bundle(
    module: Module,
    spec: ModuleSpec,
    builder_fn: Callable,
    out_dir: Path,
    logger: Logger,
) -> None:
    """Write a hand-written kernel bundle for ``module``.

    Runs ``builder_fn`` on the module's recorded example inputs; every Triton
    launch and GEMM it records through the :class:`HandwrittenKernelBuilder` becomes
    one pipeline step (see that class for the contract).
    """
    type_name = spec["type_name"]
    logger.info(f"  Writing kernel bundle for {type_name}")
    with torch.inference_mode():
        builder = HandwrittenKernelBuilder(module, spec["args"], spec.get("kwargs"))
        builder_fn(builder, module, *spec["args"], **(spec.get("kwargs") or {}))
    if not builder.steps:
        logger.warning(f"no steps recorded for {type_name}; skipping its bundle.")
        return
    bundle_dir = builder.write(out_dir, type_name, _module_meta(module, type_name))
    logger.info(f"  Wrote {bundle_dir} ({len(builder.steps)} steps)")


def _collect_and_attach_kernels(
    model: Module,
    compile_hier: Collection[type[Module]],
    module_spec: dict[Module, ModuleSpec],
    external_directory: str | PathLike | None,
    compile_static_grid: bool,
    logger: Logger,
    cutlass_tune: bool = False,
    cutlass_arch: str | None = None,
    handwritten_kernels: Mapping[type[Module], Callable] | None = None,
):
    """Run ``torch.compile`` per marked module and attach kernel bundles.

    Iterates over ``model.modules()`` and, for every module whose type is in
    ``compile_hier`` and whose spec has already reached ``EXPORTED`` state,
    re-runs the module under ``torch.compile`` inside a
    :func:`capture_compiled_kernels` context. Captured kernels are written
    to a sibling ``<type_name>.kernels/`` bundle via
    :func:`write_kernel_bundle`.

    A module type with a hand-written pipeline skips the capture: its entry in
    ``handwritten_kernels`` records the launches instead (see
    :class:`~.compile.handwritten_kernel.HandwrittenKernelBuilder`).

    Inductor's cache dir is forced to a fresh ``TemporaryDirectory`` per
    module to guarantee a cache miss — otherwise previously-compiled
    kernels may not re-fire the triton listener and the bundle would be
    silently empty.

    Args:
        model: the top-level model being exported.
        compile_hier: module types selected for kernel capture; same matching
            rule as ``hiera`` (``type(child) in compile_hier``).
        module_spec: shared spec dict from :func:`trace_module_spec`.
        external_directory: where to drop the bundle; when ``None`` the
            whole step is skipped with a warning (kernels cannot be
            inlined into the ONNX file).
        compile_static_grid: when ``True``, skip :func:`attach_grid_exprs`
            and leave ``launch.grid_expr`` null for every captured kernel.
        logger: nested logger from :func:`hyper_export`.
        cutlass_tune: when ``True``, run :func:`annotate_cutlass_config`
            on each kernel bundle after writing.
        cutlass_arch: SM architecture string passed to the CUTLASS replacement
            (e.g. ``"sm90"``). ``None`` uses the CUTLASS default.
        handwritten_kernels: hand-written kernel pipeline function per module
            type, keyed like ``compile_hier``.
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError(
            "torch.compile not available; requires torch>=2.0 for compile="
        )
    if not external_directory:
        logger.warning("compile requested but external_directory is None; skipping.")
        return
    out_dir = Path(external_directory)

    for module in model.modules():
        if type(module) not in compile_hier:
            continue
        spec = module_spec.get(module)
        if spec is None or spec.get("status") != ExportStatus.EXPORTED:
            continue
        builder_fn = (handwritten_kernels or {}).get(type(module))
        if builder_fn is not None:
            _write_handwritten_bundle(module, spec, builder_fn, out_dir, logger)
            continue
        wrapper_text = None
        with (
            TemporaryDirectory(prefix="hyperonnx_inductor_") as cache_dir,
            capture_compiled_kernels() as sink,
            capture_launch_trace(module, spec["args"], spec.get("kwargs")) as trace,
            capture_wrapper_lines() as wrapper_graph,
            # Disable thread pool to make sure listener can be triggered
            config().patch(compile_threads=1),
        ):
            orig_cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
            try:
                # Identical-shape sibling modules share one code object and
                # hit dynamo's in-memory cache (guards only check shapes) —
                # the second block then compiles nothing, the triton
                # listener never fires, and its bundle would be silently
                # empty. Reset per module to force a real compile.
                torch._dynamo.reset()
                with torch.inference_mode():
                    compiled = torch.compile(module)
                    # TODO: what if output is not a tensor?
                    output = compiled(*spec["args"], **(spec.get("kwargs") or {}))
                    trace.identify_output(output)
            finally:
                if orig_cache_dir is None:
                    os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
                else:
                    os.environ["TORCHINDUCTOR_CACHE_DIR"] = orig_cache_dir
            # The structured wrapper graph (execution order, triton↔extern
            # interleaving) comes from capture_wrapper_lines — no source
            # parsing. The raw def call() source is always kept as a debug
            # artifact; gaps only drive the vendor_lib manifest marker.
            gaps = trace.vendor_lib_gaps()
            wrapper_text = _extract_inductor_wrapper(Path(cache_dir))
        if not compile_static_grid:
            attach_grid_exprs(sink, wrapper_graph)
        type_name = spec["type_name"]
        if not sink.kernels:
            logger.warning(
                f"no kernels captured for {type_name}; module may be fully eager."
            )
            continue
        if gaps:
            logger.warning(
                f"partial triton capture for {type_name}: "
                f"{len(gaps)} buffer(s) produced by a vendor library "
                f"(cuDNN/cuBLAS, no cubin) — they appear as extern_kernel "
                f"steps in the pipeline; affected ops stay in ONNX"
            )
        module_meta = _module_meta(module, type_name)
        module_io = {
            "inputs": _spec_io(
                spec["args"], spec.get("kwargs", {}), spec["signature"], trace
            ),
            "outputs": _spec_io_from_output(output, trace),
        }
        write_kernel_bundle(
            directory=out_dir,
            type_name=type_name,
            kernels=sink.kernels,
            module_io=module_io,
            module_meta=module_meta,
            launch_trace=trace,
            wrapper_text=wrapper_text,
            wrapper_graph=wrapper_graph,
        )

        if cutlass_tune:
            try:
                from hyperonnx.compile.cutlass import annotate_cutlass_config

                bundle_dir = out_dir / legalize_path_name(f"{type_name}.kernels")
                annotate_cutlass_config(bundle_dir, arch=cutlass_arch)
            except Exception as exc:
                logger.warning(f"CUTLASS tuning failed for {type_name}: {exc}")


def _extract_inductor_wrapper(cache_dir: Path) -> str | None:
    """Find and extract the ``def call()`` body from inductor's generated wrapper.

    Inductor writes a ``.py`` wrapper per compiled graph into the cache dir.
    The wrapper embeds triton kernel sources (redundant with cubins) plus a
    ``def call(self, args):`` body that is the authoritative execution order —
    showing how triton kernel launches and ``extern_kernels`` (cuDNN/cuBLAS)
    calls interleave. This extracts just the ``call`` function via ``ast``.
    """
    for py_file in sorted(Path(cache_dir).rglob("*.py")):
        try:
            text = py_file.read_text(encoding="utf-8")
        except OSError:
            continue
        if "def call(" not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "call":
                segment = ast.get_source_segment(text, node)
                if segment:
                    return segment
    return None


def _tensor_meta(name: str, t: Tensor, trace: LaunchTraceSink | None = None) -> dict:
    """Serialise one tensor as a ``{name, dtype, shape}`` manifest entry.

    Shape is materialised as a plain list so downstream ``json.dumps`` of
    the manifest needs no custom encoder; dtype is normalised to drop the
    ``torch.`` prefix (``"torch.float16"`` → ``"float16"``). When ``trace``
    is given, ``buffer_id`` is stamped by data_ptr so the io entry links
    unambiguously to ``manifest["buffers"]`` (whose order is creation-order,
    not io-order).
    """
    entry: dict = {
        "name": name,
        "dtype": str(t.dtype).replace("torch.", ""),
        "shape": list(t.shape),
    }
    if trace is not None:
        bid = trace.buffer_id_of(t)
        if bid is not None:
            entry["buffer_id"] = bid
    return entry


def _spec_io(args, kwargs, sig, trace: LaunchTraceSink | None = None) -> list[dict]:
    """Build the manifest ``io.inputs`` list for one module's spec.

    Walks the module's forward ``sig`` (skipping ``self``), pairing
    positional ``args`` and any non-positional ``kwargs`` with their param
    names. Each tensor found is flattened via
    :func:`plain_tensor_container` and emitted through
    :func:`_tensor_meta`, preserving declaration order so the manifest
    matches the ONNX function sig exactly. When ``trace`` is given each
    entry is stamped with ``buffer_id`` (resolved by data_ptr) so it links
    unambiguously to ``manifest["buffers"]``.
    """
    out: list[dict] = []
    params = list(sig.parameters.values())
    # signature() on the bound method already omits self; only drop it
    # when present (e.g. signature captured from the unbound function).
    if params and params[0].name == "self":
        params = params[1:]
    # positional args
    for arg, param in zip(args, params):
        out.extend(
            _tensor_meta(param.name, t, trace) for t in plain_tensor_container(arg)
        )
    # kwargs not already covered positionally
    covered = {p.name for p in params[: len(args)]}
    for param in params[len(args) :]:
        if param.name in covered or param.name not in kwargs:
            continue
        out.extend(
            _tensor_meta(param.name, t, trace)
            for t in plain_tensor_container(kwargs[param.name])
        )
    return out


def _spec_io_from_output(output, trace: LaunchTraceSink | None = None) -> list[dict]:
    """Build the manifest ``io.outputs`` list from a module's traced output.

    Single-tensor outputs are named ``"output"``; multi-tensor outputs are
    indexed ``"output_0"``, ``"output_1"``, … mirroring the existing
    ``_get_output_names`` convention used to label the ONNX graph. When
    ``trace`` is given each entry is stamped with ``buffer_id`` (resolved
    by data_ptr against the launch trace).
    """
    if output is None:
        return []
    tensors = plain_tensor_container(output)
    if len(tensors) <= 1:
        return [_tensor_meta("output", t, trace) for t in tensors]
    return [_tensor_meta(f"output_{i}", t, trace) for i, t in enumerate(tensors)]


def export_hyper_onnx(  # noqa: C901
    model: Module,
    input_args: tuple,
    f: str | PathLike | BytesIO,
    *,
    kwargs: dict[str, AnyTensor] | None = None,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    opset_version: int = ONNXIFIER_OPSET.version,
    dynamo: bool = False,
    external_data: bool = False,
    hiera: Collection[type[Module]] | None = None,
    compile_hier: Collection[type[Module]] | None = None,
    compile_static_grid: bool = False,
    cutlass_tune: bool = False,
    cutlass_arch: str | None = None,
    module_spec: dict[Module, ModuleSpec] | None = None,
    handwritten_kernels: Mapping[type[Module], Callable] | None = None,
    do_optimization: bool = True,
    fold_nodes_to_functions: bool = True,
    fuse_constants_to_function: bool = True,
    external_directory: str | PathLike | None = None,
    dynamic_axes: Mapping[str, Mapping[int, str]]
    | Mapping[str, Sequence[int]]
    | None = None,
    bundled_types: Collection[str] | None = None,
    **_: Any,  # ignored options
) -> Any | None:
    r"""Export a Pytorch module to ONNX format with hierarchical structure,
    so called hyper-onnx.

    Args:
        model (Module): The model to be exported. Must be a subclass of
            :class:`torch.nn.Module`.
        input_args (tuple): Example positional inputs. Any non-Tensor arguments will be
            hard-coded into the exported model; any Tensor arguments will become inputs
            of the exported model, in the order they occur in the tuple.
        f (str | PathLike | BytesIO): The filename or a BytesIO to save the model.
        kwargs (Optional[Dict[str, AnyTensor]]): Optional example keyword inputs.
        input_names: names to assign to the input nodes of the graph, in order.
        output_names: names to assign to the output nodes of the graph, in order.
        opset_version: The version of the `default opset`_ to target.
            Must be >= 7.
        dynamo: Whether to export the model with ``torch.export`` ExportedProgram
            instead of TorchScript.
        external_data: Whether to save the model weights as an external data file.
            This is required for models with large weights that exceed the ONNX file
            size limit (2GB). When False, the weights are saved in the ONNX file with
            the model architecture.
        hiera (Optional[Collection[type[Module]]]): A container of types of module to be
            composed as a onnx function. A module of it may define
            ``onnx_attributes()`` returning a dict of the attributes of the
            node calling its function: a number, a string or a list of
            either, for a runtime to configure a native implementation of
            the function with, on either exporter.
        compile_hier (Optional[Collection[type[Module]]]): Module types to
            additionally run through ``torch.compile`` and capture as a kernel
            bundle. ``compile_hier`` is a strict subset of ``hiera``: any type in
            ``compile_hier`` but not ``hiera`` is auto-promoted. Each captured
            module produces a sibling ``<type_name>.kernels/`` directory next
            to its ONNX function body; deleting that directory yields a model
            indistinguishable from one exported without ``compile_hier``. Requires
            ``external_directory`` (kernels cannot be inlined into the ONNX).
        compile_static_grid (bool): When True, skip grid-AST extraction and
            leave ``launch.grid_expr`` null for every captured kernel. Use for
            fixed-shape deployments where the runtime will only ever launch
            on the captured shape. Defaults to False.
        handwritten_kernels (Optional[Mapping[type[Module], Callable]]): Hand-written
            kernel pipelines per module type, keyed like ``compile_hier``;
            a listed type skips the ``torch.compile`` capture and its bundle
            is whatever its pipeline function records through a
            :class:`~.compile.handwritten_kernel.HandwrittenKernelBuilder`.
        module_spec (Optional[Dict[Module, ModuleSpec]]): A dictionary to store the
            detail spec of modules.
        do_optimization: Whether to optimize the exported ONNX model.
        fold_nodes_to_functions: Whether to compose individual nodes into a function.
            Defaults to True.
        fuse_constants_to_function: Whether to fuse constants into function.
            Defaults to True.
        bundled_types (Optional[Collection[str]]): Type names of the modules
            that end up with a kernel bundle; their functions keep constant
            inputs on the call site. Internal: derived from ``compile_hier``,
            and handed down by a hierarchical export to its nested graphs.
        external_directory (Optional[str | PathLike]): The directory to save the onnx
            model exported to be composed. If not specified, the model will be saved
            in the memory. Set to True if functions to be composed are too large.

    .. _default opset: https://github.com/onnx/onnx/blob/master/docs/Operators.md
    """

    model_typename = type(model).__name__
    logger = nest(model_typename)
    # torch.onnx.export defaults to TrainingMode.TRAINING_MODE and flips
    # the whole model to train during tracing; kernel capture must compile
    # each module under the mode the caller actually set. The wrapper's
    # own flag says nothing about submodules (an eval'd inner model inside
    # a train-mode wrapper is common), so preserve per-module flags.
    module_training_flags = {m: m.training for m in model.modules()}
    if compile_hier:
        hiera = set(hiera or []) | set(compile_hier)
    if _:
        ignored_params = "\n  ".join(_.keys())
        logger.warning(f"These arguments are ignored:\n  {ignored_params}")
    if external_data and external_directory is None:
        logger.warning("external_data is True but external_directory is not specified.")
        external_directory = Path.cwd()
        logger.info(f"using external_directory={external_directory}.")
    if external_directory:
        external_directory = Path(external_directory)
        external_directory.mkdir(parents=True, exist_ok=True)
    logger.info(f"Exporting {model_typename}")

    if module_spec is None:
        module_spec = default_module_spec()
    if not hiera or (model in module_spec and len(module_spec) == 1):
        logger.info(f"  Exporting hiera {model_typename}")
        for _dyn in (dynamo, not dynamo):  # fallback
            try:
                return torch_export_handle_lower_version(
                    model,
                    input_args,
                    f,  # type: ignore
                    kwargs=kwargs,
                    input_names=input_names,
                    output_names=output_names,
                    opset_version=opset_version,
                    dynamo=_dyn,
                    external_data=external_data,
                    dynamic_axes=dynamic_axes,
                )
            except RuntimeError as ex:
                if _dyn == dynamo:
                    logger.warning(
                        f"  Failed to export {model_typename}, "
                        f"try use dynamo={not _dyn}, "
                        "set ONNXIFIER_LOG_LEVEL=DEBUG to see error logs."
                    )
                logger.debug(f"  <<<\n{ex}")
        raise RuntimeError(f"  Failed to export {model_typename}.")

    # forward to record the modules' spec, and only forward once
    if model not in module_spec or module_spec[model]["status"] == ExportStatus.INITED:
        trace_module_spec(
            model=model,
            input_args=input_args,
            kwargs=kwargs,
            opset_version=opset_version,
            hiera=hiera,
            module_spec=module_spec,
            dynamo=dynamo,
        )

    if compile_hier and bundled_types is None:
        bundled_types = {
            spec["type_name"]
            for module, spec in module_spec.items()
            if type(module) in compile_hier
        }

    _export_hiera(
        opset_version=opset_version,
        dynamo=dynamo,
        external_data=external_data,
        do_optimization=do_optimization,
        fold_nodes_to_functions=fold_nodes_to_functions,
        fuse_constants_to_function=fuse_constants_to_function,
        external_directory=external_directory,
        module_spec=module_spec,
        hiera=hiera,
        logger=logger,
        bundled_types=bundled_types or (),
    )

    if compile_hier:
        # Undo any exporter-imposed mode flips before compiling (the
        # captured BN semantics would otherwise silently be training-mode).
        for m, flag in module_training_flags.items():
            m.training = flag
        _collect_and_attach_kernels(
            model=model,
            compile_hier=compile_hier,
            module_spec=module_spec,
            external_directory=external_directory,
            compile_static_grid=compile_static_grid,
            logger=logger,
            cutlass_tune=cutlass_tune,
            cutlass_arch=cutlass_arch,
            handwritten_kernels=handwritten_kernels,
        )

    if model in module_spec:
        spec = module_spec[model]
        model_typename = spec["type_name"]
        if not input_names:
            input_names = spec["input_names"]
        if not output_names:
            output_names = spec["output_names"]

    with replace_with_duck_module(model, dynamo, module_spec) as tb, BytesIO() as mb:
        model_path: BytesIO | Path = mb
        if external_directory:
            modelname = legalize_path_name(f"{model_typename}_combined.onnx")
            model_path = Path(external_directory) / modelname
        logger.info(f"Combining {model_typename} to {model_path}")
        try:
            torch_export_handle_lower_version(
                model,
                input_args,
                model_path,  # type: ignore
                kwargs=kwargs,
                input_names=input_names,
                output_names=output_names,
                opset_version=opset_version,
                dynamic_axes=dynamic_axes,
                dynamo=dynamo,
                external_data=external_data,
                custom_translation_table=tb,
            )
        except RuntimeError as e:
            raise RuntimeError(f"Failed to export {model_typename}") from e
        if isinstance(model_path, Path):
            onnx_model = onnx.load_model(model_path, load_external_data=False)
        else:
            onnx_model = onnx.load_model_from_string(model_path.getvalue())

    typenames: list[str] = [module_spec[i]["type_name"] for i in module_spec]
    for node in onnx_model.graph.node:
        if node.op_type in typenames:
            node.domain = HYPER_DOMAIN  # add domain tag to run rewriter
    base_dir = str(external_directory) if external_directory else None
    graph = OnnxGraph(onnx_model, base_dir=base_dir)
    # Same as _export_hiera: external tensors are restored before passing
    # the graph to ONNXifier and written back as external data at save().
    graph.restore_tensors_from_external()
    passes: list[Any]
    passes = [ComposeOnnxAsFunctionRewriter(HYPER_DOMAIN, tuple(module_spec.values()))]
    if do_optimization:
        passes.extend(OPTIMIZER_PASSES)
    if fold_nodes_to_functions:
        passes.append(ComposeNodesToFunctionsRewriter(model_typename))
    if fuse_constants_to_function:
        # A bundled module is replayed as one plugin fed the inputs its
        # manifest lists: a constant folded into its function drops one.
        passes.append(
            FuseConstantsToFunctionRewriter(exclude_functions=bundled_types or ())
        )
    with chdir(external_directory):
        graph = PassManager(
            # onnxsim always fail to process large models, so we bypass it.
            passes,
            exclude=["onnx_simplifier"] if external_data else [],
        ).optimize(graph, strict=False)
    if graph.external_base is None and external_data:
        graph.external_base = external_directory
    logger.info(f"Saving hyper-onnx {model_typename}...")
    graph.save(f, check=False, save_as_external_data=external_data)
    logger.info(f"{model_typename} saved to {f}")
