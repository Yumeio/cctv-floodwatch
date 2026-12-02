"""TensorRT / ONNX Runtime water segmenter (fixed BGR 512x384 NHWC contract).

Backend selection order:
1. Direct TensorRT (``tensorrt`` + ``cuda.bindings.runtime`` or ``cuda.cudart``) with ``.engine``;
2. ONNX Runtime with TensorrtExecutionProvider (``.onnx``);
3. ONNX Runtime CPUExecutionProvider (``.onnx``);
4. :class:`~floodwatch.models.registry.ModelNotFoundError`.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.models.registry import ModelNotFoundError

# OpenCV order: (width, height). Must stay aligned with calibration contract.
INPUT_SIZE = (512, 384)
MASK_THRESHOLD = 0.5


def device_index(device: Any) -> int:
    if isinstance(device, int):
        return device
    if not isinstance(device, str):
        index = getattr(device, "index", None)
        if index is not None:
            return int(index)
    text = str(device)
    if text.startswith("cuda:"):
        return int(text.split(":", 1)[1])
    try:
        return int(text)
    except ValueError:
        return 0


def is_cpu_device(device: Any) -> bool:
    if isinstance(device, str):
        return device.strip().lower() == "cpu"
    return getattr(device, "type", None) == "cpu"


def _two_channel_probability(array: np.ndarray, axis: int) -> np.ndarray:
    array = array.astype(np.float32)
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        shifted = array - array.max(axis=axis, keepdims=True)
        exp = np.exp(shifted)
        array = exp / exp.sum(axis=axis, keepdims=True)
    return np.take(array, 1, axis=axis)


def probability_map(output: Any) -> np.ndarray:
    """Normalize ``HxW``, ``1xHxW``, ``2xHxW``, ``HxWx1`` or ``HxWx2`` (with optional batch=1) to ``[0,1]``."""
    array = np.asarray(output)
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got {array.shape[0]}")
        array = array[0]
    if array.ndim == 2:
        prob = array.astype(np.float32)
    elif array.ndim == 3:
        if array.shape[0] == 2:
            prob = _two_channel_probability(array, axis=0)
        elif array.shape[-1] == 2:
            prob = _two_channel_probability(array, axis=-1)
        elif array.shape[0] == 1:
            prob = array[0].astype(np.float32)
        elif array.shape[-1] == 1:
            prob = array[..., 0].astype(np.float32)
        else:
            raise ValueError(f"cannot interpret segmentation output shape {array.shape}")
    else:
        raise ValueError(f"cannot interpret segmentation output shape {array.shape}")
    if not np.all(np.isfinite(prob)):
        raise ValueError("segmentation output contains non-finite values")
    if prob.size and (float(prob.min()) < 0.0 or float(prob.max()) > 1.0):
        prob = 1.0 / (1.0 + np.exp(-prob))
    return prob


class _TensorRTBackend:
    name = "tensorrt"

    def __init__(self, engine_path: str | Path, device: int = 0):
        import tensorrt as trt

        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart

        self.trt, self.cudart = trt, cudart
        self.device = int(device)
        self._buffers: list[int] = []
        self._stream: int | None = None
        self._check(cudart.cudaSetDevice(self.device)[0], "cudaSetDevice")
        self._runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self._runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"TensorRT could not create execution context for {engine_path}")
        self._new_api = hasattr(self.engine, "num_io_tensors")
        self._input_name, self._output_name = self._io_names()
        self._input_shape, self.layout = self._input_shape_and_layout()
        self._set_input_shape()
        self._output_shape = self._output_shape_after_binding()
        self._input_dtype = self._binding_dtype(self._input_name)
        self._output_dtype = self._binding_dtype(self._output_name)
        self._d_input = self._malloc(int(np.prod(self._input_shape)) * self._input_dtype.itemsize)
        self._d_output = self._malloc(int(np.prod(self._output_shape)) * self._output_dtype.itemsize)
        err, stream = self.cudart.cudaStreamCreate()
        self._check(err, "cudaStreamCreate")
        self._stream = stream

    def _io_names(self) -> tuple[str, str]:
        if self._new_api:
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            inputs = [n for n in names if self.engine.get_tensor_mode(n) == self.trt.TensorIOMode.INPUT]
            outputs = [n for n in names if self.engine.get_tensor_mode(n) == self.trt.TensorIOMode.OUTPUT]
        else:
            names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
            inputs = [n for n in names if self.engine.binding_is_input(n)]
            outputs = [n for n in names if not self.engine.binding_is_input(n)]
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"expected one input and one output tensor, got {inputs} -> {outputs}")
        return inputs[0], outputs[0]

    def _tensor_shape(self, name: str) -> list[int]:
        if self._new_api:
            return [int(v) for v in self.context.get_tensor_shape(name)]
        return [int(v) for v in self.context.get_binding_shape(self.engine.get_binding_index(name))]

    def _input_shape_and_layout(self) -> tuple[list[int], str]:
        shape = self._tensor_shape(self._input_name)
        if len(shape) != 4:
            raise RuntimeError(f"expected 4-D input, got {shape}")
        layout = "nchw" if shape[1] == 3 and shape[-1] != 3 else "nhwc"
        default = [1, 3, INPUT_SIZE[1], INPUT_SIZE[0]] if layout == "nchw" else [1, INPUT_SIZE[1], INPUT_SIZE[0], 3]
        shape = [default[i] if v < 0 else v for i, v in enumerate(shape)]
        shape[0] = max(1, shape[0])
        return shape, layout

    def _set_input_shape(self) -> None:
        if self._new_api:
            ok = self.context.set_input_shape(self._input_name, tuple(self._input_shape))
        else:
            ok = self.context.set_binding_shape(self.engine.get_binding_index(self._input_name), tuple(self._input_shape))
        if ok is False:
            raise RuntimeError(f"TensorRT rejected input shape {self._input_shape}")

    def _output_shape_after_binding(self) -> list[int]:
        shape = self._tensor_shape(self._output_name)
        if any(v < 0 for v in shape):
            raise RuntimeError(f"output shape still dynamic after binding: {shape}")
        return shape

    def _binding_dtype(self, name: str) -> np.dtype:
        if self._new_api:
            trt_dtype = self.engine.get_tensor_dtype(name)
        else:
            trt_dtype = self.engine.get_binding_dtype(self.engine.get_binding_index(name))
        return np.dtype(self.trt.nptype(trt_dtype))

    def _check(self, err: Any, what: str) -> None:
        if err != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{what} failed: {err}")

    def _malloc(self, nbytes: int) -> int:
        err, pointer = self.cudart.cudaMalloc(int(nbytes))
        self._check(err, "cudaMalloc")
        self._buffers.append(pointer)
        return pointer

    def infer(self, batch: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(batch, dtype=self._input_dtype)
        if self.layout == "nchw":
            array = np.ascontiguousarray(array.transpose(0, 3, 1, 2))
        if list(array.shape) != list(self._input_shape):
            raise ValueError(f"input shape {array.shape} does not match engine {self._input_shape}")
        self._check(
            self.cudart.cudaMemcpy(
                self._d_input, array.ctypes.data, array.nbytes, self.cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
            )[0],
            "cudaMemcpy(host->device)",
        )
        if self._new_api:
            self.context.set_tensor_address(self._input_name, int(self._d_input))
            self.context.set_tensor_address(self._output_name, int(self._d_output))
            ok = self.context.execute_async_v3(int(self._stream))
        else:
            bindings = [0] * self.engine.num_bindings
            bindings[self.engine.get_binding_index(self._input_name)] = int(self._d_input)
            bindings[self.engine.get_binding_index(self._output_name)] = int(self._d_output)
            ok = self.context.execute_async_v2(bindings=bindings, stream_handle=int(self._stream))
        if not ok:
            raise RuntimeError("TensorRT execution failed")
        self._check(self.cudart.cudaStreamSynchronize(self._stream)[0], "cudaStreamSynchronize")
        host = np.empty(self._output_shape, dtype=self._output_dtype)
        self._check(
            self.cudart.cudaMemcpy(
                host.ctypes.data, self._d_output, host.nbytes, self.cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
            )[0],
            "cudaMemcpy(device->host)",
        )
        return host

    def close(self) -> None:
        for pointer in self._buffers:
            try:
                self.cudart.cudaFree(pointer)
            except Exception:
                pass
        self._buffers.clear()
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


class _OrtBackend:
    def __init__(self, onnx_path: str | Path, device: int = 0, *, prefer_tensorrt: bool = True):
        import onnxruntime as ort

        available = set(ort.get_available_providers())
        want_trt = bool(prefer_tensorrt and "TensorrtExecutionProvider" in available)
        providers: list[Any] = []
        if want_trt:
            cache = Path(tempfile.gettempdir()) / "floodwatch_trt_cache"
            cache.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "device_id": int(device),
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(cache),
                    },
                )
            )
        providers.append("CPUExecutionProvider")
        self.fallback_reason: str | None = None
        try:
            self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        except Exception as exc:
            if not want_trt:
                raise
            self.fallback_reason = f"TensorRT EP failed ({type(exc).__name__}: {exc}); using CPU"
            self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        used = self.session.get_providers()
        if want_trt and "TensorrtExecutionProvider" not in used:
            self.fallback_reason = f"TensorRT EP requested but session used {', '.join(used)}"
        self.name = "onnxruntime-tensorrt" if "TensorrtExecutionProvider" in used else "onnxruntime-cpu"
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = list(input_meta.shape or [])
        self.layout = "nchw" if len(shape) == 4 and shape[1] == 3 else "nhwc"

    def infer(self, batch: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(batch, dtype=np.float32)
        if self.layout == "nchw":
            array = np.ascontiguousarray(array.transpose(0, 3, 1, 2))
        return np.asarray(self.session.run(None, {self.input_name: array})[0])


class TrtOnnxSegmenter:
    """Water mask + fraction from a TensorRT/ONNX segmentation model (BGR 512x384 /255)."""

    INPUT_SIZE = INPUT_SIZE

    def __init__(
        self,
        engine_path: str | Path | None,
        onnx_path: str | Path | None = None,
        device: Any = 0,
        *,
        predict_fn: Callable[[np.ndarray], Any] | None = None,
    ):
        self.engine_path = None if engine_path is None else Path(engine_path)
        self.onnx_path = None if onnx_path is None else Path(onnx_path)
        self.device = device_index(device)
        self.cpu_only = is_cpu_device(device)
        self._predict_fn = predict_fn
        self._backend: _TensorRTBackend | _OrtBackend | None = None
        self.backend: str | None = None
        self.backend_detail: dict[str, Any] = {}
        if predict_fn is not None:
            self.backend = "injected"
            self.backend_detail = {"reason": "predict_fn injection"}
        else:
            self._init_backend()

    def _rebuilt_trt_paths(self) -> tuple[Path, Path] | None:
        if self.cpu_only or self.onnx_path is None or not self.onnx_path.is_file():
            return None
        try:
            import tensorrt as trt

            from floodwatch.models.registry import sha256_file
        except Exception:
            return None
        cache_dir = Path(tempfile.gettempdir()) / "floodwatch_trt_cache"
        onnx_tag = sha256_file(self.onnx_path)[:12]
        ver = str(getattr(trt, "__version__", "unknown")).replace(" ", "_")
        rebuilt = cache_dir / f"{self.onnx_path.stem}_{onnx_tag}_trt{ver}_fp16.engine"
        eng_tag = (
            sha256_file(self.engine_path)[:12]
            if (self.engine_path is not None and self.engine_path.is_file())
            else "noeng"
        )
        marker = cache_dir / f"{self.onnx_path.stem}_{eng_tag}_{onnx_tag}_trt{ver}.incompat"
        return rebuilt, marker

    def _init_backend(self) -> None:
        problems: list[str] = []
        cache_paths = self._rebuilt_trt_paths()
        if cache_paths is not None:
            rebuilt, marker = cache_paths
            if rebuilt.is_file() and marker.is_file():
                try:
                    self._backend = _TensorRTBackend(rebuilt, self.device)
                    self.backend = self._backend.name
                    self.backend_detail = {"engine": str(rebuilt), "rebuilt_from_onnx": str(self.onnx_path)}
                    return
                except Exception as exc:
                    problems.append(f"cached TensorRT rebuild failed: {type(exc).__name__}: {exc}")

        if self.cpu_only:
            problems.append("CPU requested; skipping TensorRT engine")
        elif self.engine_path is not None and self.engine_path.is_file():
            try:
                self._backend = _TensorRTBackend(self.engine_path, self.device)
                self.backend = self._backend.name
                self.backend_detail = {"engine": str(self.engine_path)}
                return
            except ImportError as exc:
                problems.append(f"direct TensorRT unavailable: {exc}")
            except Exception as exc:
                problems.append(f"direct TensorRT failed: {type(exc).__name__}: {exc}")
        else:
            problems.append(f"TensorRT engine not found: {self.engine_path or '(not provided)'}")

        if cache_paths is not None:
            rebuilt, marker = cache_paths
            try:
                from floodwatch.runtime.trt_stages import build_trt_engine

                rebuilt.parent.mkdir(parents=True, exist_ok=True)
                if not rebuilt.is_file():
                    build_trt_engine(self.onnx_path, rebuilt, fp16=True, device=self.device)
                self._backend = _TensorRTBackend(rebuilt, self.device)
                marker.write_text("ok", encoding="utf-8")
                self.backend = self._backend.name
                self.backend_detail = {"engine": str(rebuilt), "rebuilt_from_onnx": str(self.onnx_path)}
                return
            except Exception as exc:
                problems.append(f"TensorRT cache rebuild failed: {type(exc).__name__}: {exc}")

        if self.onnx_path is not None and self.onnx_path.is_file():
            try:
                backend = _OrtBackend(self.onnx_path, self.device, prefer_tensorrt=not self.cpu_only)
                self._backend = backend
                self.backend = backend.name
                self.backend_detail = {"onnx": str(self.onnx_path)}
                if backend.fallback_reason:
                    self.backend_detail["fallback_reason"] = backend.fallback_reason
                return
            except ImportError as exc:
                problems.append(f"ONNX Runtime unavailable: {exc}")
            except Exception as exc:
                problems.append(f"ONNX Runtime failed: {type(exc).__name__}: {exc}")
        else:
            problems.append(f"ONNX model not found: {self.onnx_path}")

        raise ModelNotFoundError(
            "no usable water-segmenter backend. Tried:\n  - " + "\n  - ".join(problems)
        )

    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        """PIL RGB -> OpenCV BGR -> 512x384 -> float32/255 NHWC batch=1."""
        import cv2

        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        return (resized.astype(np.float32) / 255.0)[None, ...]

    @staticmethod
    def mask_from_output(output: Any, size: tuple[int, int]) -> np.ndarray:
        import cv2

        prob = probability_map(output)
        small = (prob >= MASK_THRESHOLD).astype(np.uint8)
        return cv2.resize(small, (int(size[0]), int(size[1])), interpolation=cv2.INTER_NEAREST)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        batch = self.preprocess(image)
        output = self._predict_fn(batch) if self._predict_fn is not None else self._backend.infer(batch)
        mask = self.mask_from_output(output, image.size)
        return {"mask": mask, "fraction": float(mask.mean()), "backend": self.backend}

    def close(self) -> None:
        if self._backend is not None and hasattr(self._backend, "close"):
            self._backend.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


TensorRTSegmenter = TrtOnnxSegmenter
