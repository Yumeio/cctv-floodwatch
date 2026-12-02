"""Native TensorRT FP16 engine builder and multi-tensor execution session for FloodWatch v2."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.models.registry import ModelNotFoundError
from floodwatch.models.trt_segmenter import device_index

_TRT_LOGGER: Any = None


def _get_trt_logger(trt_mod: Any) -> Any:
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        _TRT_LOGGER = trt_mod.Logger(trt_mod.Logger.WARNING)
    return _TRT_LOGGER


@dataclass(frozen=True)
class _TensorMeta:
    name: str
    shape: list[int | str]


_TRT_LOGGER: Any = None


def _get_trt_logger(trt_mod: Any) -> Any:
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        _TRT_LOGGER = trt_mod.Logger(trt_mod.Logger.WARNING)
    return _TRT_LOGGER


@dataclass(frozen=True)
class _ModelMeta:
    custom_metadata_map: dict[str, str]


def _default_profile_bounds(name: str, shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Build sensible min/opt/max optimization-profile bounds for dynamic batch shapes."""
    if name == "images":
        # WaterPresenceNet runs single-frame inference; fixing batch=1 avoids slow dynamic Transformer tactics.
        static = tuple(1 if d < 0 else d for d in shape)
        return (static, static, static)
    # SubmergenceNet crops/groups/geom: max_objects defaults to 12 in fusion.json.
    return (
        tuple(1 if d < 0 else d for d in shape),
        tuple(4 if d < 0 else d for d in shape),
        tuple(16 if d < 0 else d for d in shape),
    )


def build_trt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    *,
    fp16: bool = True,
    workspace_mb: int = 512,
    opt_level: int = 2,
    device: Any = 0,
) -> Path:
    """Compile an ONNX model into a serialized TensorRT (FP16) engine."""
    import tensorrt as trt

    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart

    src = Path(onnx_path)
    dst = Path(engine_path)
    if not src.is_file():
        raise ModelNotFoundError(f"ONNX source not found for TensorRT build: {src}")

    err = cudart.cudaSetDevice(device_index(device))[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaSetDevice failed: {err}")

    logger = _get_trt_logger(trt)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT failed to parse {src}:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) << 20)
    if hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = int(opt_level)
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    cache_path = Path(tempfile.gettempdir()) / "floodwatch_trt_timing.cache"
    cache_bytes = cache_path.read_bytes() if cache_path.is_file() else b""
    timing_cache = config.create_timing_cache(cache_bytes)
    config.set_timing_cache(timing_cache, ignore_mismatch=False)

    has_dynamic = any(
        any(d < 0 for d in tuple(network.get_input(i).shape))
        for i in range(network.num_inputs)
    )
    if has_dynamic:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            shp = tuple(int(d) for d in inp.shape)
            mn, opt, mx = _default_profile_bounds(inp.name, shp)
            profile.set_shape(inp.name, mn, opt, mx)
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build engine for {src}")
    try:
        cache_path.write_bytes(bytes(timing_cache.serialize()))
    except Exception:
        pass

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(bytes(serialized))
    os.replace(tmp, dst)
    return dst


def _read_onnx_metadata(onnx_path: str | Path | None) -> dict[str, str]:
    if onnx_path is None or not Path(onnx_path).is_file():
        return {}
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
        return {p.key: p.value for p in model.metadata_props}
    except Exception:
        return {}


class TrtEngineSession:
    """Drop-in session adapter over a TensorRT ``.engine`` matching ONNX Runtime's ``run()`` interface."""

    def __init__(
        self,
        engine_path: str | Path,
        device: Any = 0,
        *,
        onnx_path: str | Path | None = None,
    ):
        import tensorrt as trt

        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart

        self.trt = trt
        self.cudart = cudart
        self.engine_path = Path(engine_path)
        if not self.engine_path.is_file():
            raise ModelNotFoundError(f"TensorRT engine not found: {self.engine_path}")

        self.device = device_index(device)
        self._d_bufs: dict[str, tuple[int, int]] = {}  # name -> (ptr, capacity_bytes)
        self._stream: int | None = None
        self._check(cudart.cudaSetDevice(self.device)[0], "cudaSetDevice")
        self._logger = _get_trt_logger(trt)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {self.engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"TensorRT could not create execution context for {self.engine_path}")

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self._input_names = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self._output_names = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self._dtypes = {n: np.dtype(trt.nptype(self.engine.get_tensor_dtype(n))) for n in names}
        self._input_metas = [
            _TensorMeta(n, ["batch" if d < 0 else int(d) for d in self.engine.get_tensor_shape(n)])
            for n in self._input_names
        ]
        self._output_metas = [
            _TensorMeta(n, ["batch" if d < 0 else int(d) for d in self.engine.get_tensor_shape(n)])
            for n in self._output_names
        ]
        self._meta = _ModelMeta(_read_onnx_metadata(onnx_path))

        err, stream = cudart.cudaStreamCreate()
        self._check(err, "cudaStreamCreate")
        self._stream = stream

    def get_inputs(self) -> list[_TensorMeta]:
        return list(self._input_metas)

    def get_outputs(self) -> list[_TensorMeta]:
        return list(self._output_metas)

    def get_modelmeta(self) -> _ModelMeta:
        return self._meta

    def get_providers(self) -> list[str]:
        return ["TensorrtNativeFP16"]

    def _check(self, err: Any, what: str) -> None:
        if err != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{what} failed: {err}")

    def _ensure_buf(self, name: str, nbytes: int) -> int:
        nbytes = max(int(nbytes), 1)
        prev = self._d_bufs.get(name)
        if prev is not None and prev[1] >= nbytes:
            return prev[0]
        if prev is not None:
            self._check(self.cudart.cudaFree(prev[0])[0], "cudaFree")
        err, ptr = self.cudart.cudaMalloc(nbytes)
        self._check(err, "cudaMalloc")
        self._d_bufs[name] = (ptr, nbytes)
        return ptr

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self._check(self.cudart.cudaSetDevice(self.device)[0], "cudaSetDevice")
        for name in self._input_names:
            arr = np.ascontiguousarray(feed[name], dtype=self._dtypes[name])
            if not self.context.set_input_shape(name, tuple(arr.shape)):
                raise RuntimeError(f"TensorRT rejected shape {arr.shape} for input {name!r}")
            ptr = self._ensure_buf(name, arr.nbytes)
            self._check(
                self.cudart.cudaMemcpyAsync(
                    ptr,
                    arr.ctypes.data,
                    arr.nbytes,
                    self.cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    int(self._stream),
                )[0],
                f"cudaMemcpyAsync(H2D:{name})",
            )
            self.context.set_tensor_address(name, int(ptr))

        host_outs: list[np.ndarray] = []
        for name in self._output_names:
            shape = tuple(int(v) for v in self.context.get_tensor_shape(name))
            if any(v < 0 for v in shape):
                raise RuntimeError(f"TensorRT output {name!r} has unresolved shape {shape}")
            out_arr = np.empty(shape, dtype=self._dtypes[name])
            ptr = self._ensure_buf(name, out_arr.nbytes)
            self.context.set_tensor_address(name, int(ptr))
            host_outs.append(out_arr)

        if not self.context.execute_async_v3(int(self._stream)):
            raise RuntimeError(f"TensorRT execution failed for {self.engine_path.name}")

        for name, out_arr in zip(self._output_names, host_outs):
            ptr = self._d_bufs[name][0]
            self._check(
                self.cudart.cudaMemcpyAsync(
                    out_arr.ctypes.data,
                    ptr,
                    out_arr.nbytes,
                    self.cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    int(self._stream),
                )[0],
                f"cudaMemcpyAsync(D2H:{name})",
            )
        self._check(self.cudart.cudaStreamSynchronize(int(self._stream))[0], "cudaStreamSynchronize")
        return host_outs

    def close(self) -> None:
        for ptr, _cap in self._d_bufs.values():
            try:
                self.cudart.cudaFree(ptr)
            except Exception:
                pass
        self._d_bufs.clear()
        if self._stream is not None:
            try:
                self.cudart.cudaStreamDestroy(self._stream)
            except Exception:
                pass
            self._stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
