#include "floodwatch/trt_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

namespace floodwatch {

namespace fs = std::filesystem;

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= min_sev_) {
        std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
}

namespace {

using CreateRuntimeFn = void* (*)(void*, int32_t);
using GetVersionFn = int32_t (*)();

std::vector<char> read_binary_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open TensorRT engine file: " + path);
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Empty TensorRT engine file: " + path);
    }
    std::vector<char> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), sz)) {
        throw std::runtime_error("Failed reading TensorRT engine file: " + path);
    }
    return buf;
}

}  // namespace

void TrtBackend::load_nvinfer_library(const std::string& trt_lib_dir) {
    std::vector<fs::path> search_dirs;
    if (!trt_lib_dir.empty()) search_dirs.emplace_back(trt_lib_dir);
    if (const char* env_dir = std::getenv("TENSORRT_LIB_DIR"); env_dir && *env_dir) {
        search_dirs.emplace_back(env_dir);
    }
    // Common repo-local venv locations
    search_dirs.emplace_back(".venv/Lib/site-packages/tensorrt_libs");
    search_dirs.emplace_back("../.venv/Lib/site-packages/tensorrt_libs");
    search_dirs.emplace_back("../../.venv/Lib/site-packages/tensorrt_libs");

#if defined(_WIN32)
    // Also add executable directory and parent .venv
    char exe_buf[MAX_PATH] = {};
    if (GetModuleFileNameA(nullptr, exe_buf, MAX_PATH) > 0) {
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        search_dirs.push_back(exe_dir);
        search_dirs.push_back(exe_dir / ".." / ".." / ".venv" / "Lib" / "site-packages" / "tensorrt_libs");
    }

    const char* dll_name = "nvinfer_10.dll";
    for (const auto& dir : search_dirs) {
        std::error_code ec;
        fs::path cand = fs::absolute(dir / dll_name, ec);
        if (!ec && fs::is_regular_file(cand, ec)) {
            std::wstring wcand = cand.wstring();
            HMODULE h = LoadLibraryExW(wcand.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (h == nullptr) {
                h = LoadLibraryW(wcand.c_str());
            }
            if (h != nullptr) {
                dll_handle_ = static_cast<void*>(h);
                break;
            }
        }
    }
    if (dll_handle_ == nullptr) {
        HMODULE h = LoadLibraryA(dll_name);
        if (h != nullptr) dll_handle_ = static_cast<void*>(h);
    }
    if (dll_handle_ == nullptr) {
        throw std::runtime_error(
            "Failed to load nvinfer_10.dll. Set TENSORRT_LIB_DIR or pass trt_lib_dir to FloodEngine."
        );
    }
    auto get_ver = reinterpret_cast<GetVersionFn>(
        GetProcAddress(static_cast<HMODULE>(dll_handle_), "getInferLibVersion")
    );
    auto create_rt = reinterpret_cast<CreateRuntimeFn>(
        GetProcAddress(static_cast<HMODULE>(dll_handle_), "createInferRuntime_INTERNAL")
    );
#else
    const char* so_name = "libnvinfer.so.10";
    for (const auto& dir : search_dirs) {
        fs::path cand = dir / so_name;
        if (fs::is_regular_file(cand)) {
            dll_handle_ = dlopen(cand.string().c_str(), RTLD_LAZY | RTLD_GLOBAL);
            if (dll_handle_ != nullptr) break;
        }
    }
    if (dll_handle_ == nullptr) {
        dll_handle_ = dlopen(so_name, RTLD_LAZY | RTLD_GLOBAL);
    }
    if (dll_handle_ == nullptr) {
        throw std::runtime_error("Failed to load libnvinfer.so.10");
    }
    auto get_ver = reinterpret_cast<GetVersionFn>(dlsym(dll_handle_, "getInferLibVersion"));
    auto create_rt = reinterpret_cast<CreateRuntimeFn>(dlsym(dll_handle_, "createInferRuntime_INTERNAL"));
#endif

    if (!create_rt) {
        throw std::runtime_error("createInferRuntime_INTERNAL not found in TensorRT library");
    }
    trt_version_ = get_ver ? get_ver() : (NV_TENSORRT_MAJOR * 10000 + NV_TENSORRT_MINOR * 100 + NV_TENSORRT_PATCH);

    auto* raw_rt = static_cast<nvinfer1::IRuntime*>(create_rt(&logger_, trt_version_));
    if (!raw_rt) {
        throw std::runtime_error("createInferRuntime_INTERNAL returned nullptr");
    }
    runtime_.reset(raw_rt);
}

TrtStageHandle TrtBackend::load_engine_file(const std::string& path) {
    auto bytes = read_binary_file(path);
    TrtStageHandle h{};
    h.engine.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!h.engine) {
        throw std::runtime_error("TensorRT failed to deserialize engine: " + path);
    }
    h.context.reset(h.engine->createExecutionContext());
    if (!h.context) {
        throw std::runtime_error("TensorRT failed to create execution context: " + path);
    }
    const int32_t n_io = h.engine->getNbIOTensors();
    for (int32_t i = 0; i < n_io; ++i) {
        const char* name = h.engine->getIOTensorName(i);
        const auto mode = h.engine->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            if (h.input_name.empty()) {
                h.input_name = name;
                h.input_is_fp16 = (h.engine->getTensorDataType(name) == nvinfer1::DataType::kHALF);
            }
        } else {
            h.output_names.emplace_back(name);
        }
    }
    return h;
}

TrtBackend::TrtBackend(const std::string& models_dir, const std::string& trt_lib_dir, DeviceArena& arena) {
    if (cudaSetDevice(arena.device_id()) != cudaSuccess) {
        throw std::runtime_error("cudaSetDevice failed in TrtBackend");
    }
    load_nvinfer_library(trt_lib_dir);

    const fs::path root(models_dir);
    wp_ = load_engine_file((root / "water_presence_fp16.engine").string());
    det_ = load_engine_file((root / "detector_fp16.engine").string());
    sub_ = load_engine_file((root / "submergence_fp16.engine").string());

    bind_arena(arena, kMaxObjects);
}

TrtBackend::~TrtBackend() {
    // Explicitly destroy contexts & engines before runtime
    sub_.context.reset();
    sub_.engine.reset();
    det_.context.reset();
    det_.engine.reset();
    wp_.context.reset();
    wp_.engine.reset();
    runtime_.reset();
}

void TrtBackend::bind_arena(DeviceArena& arena, int32_t submergence_batch) {
    // 1. WaterPresence: images [1,3,384,384] -> water_logits [1,1,384,384], presence_logit [1]
    {
        auto* ctx = wp_.context.get();
        ctx->setInputShape("images", nvinfer1::Dims4{1, 3, kWpHeight, kWpWidth});
        void* in_ptr = wp_.input_is_fp16 ? static_cast<void*>(arena.d_wp_in_fp16) : static_cast<void*>(arena.d_wp_in);
        if (!ctx->setTensorAddress("images", in_ptr)) {
            throw std::runtime_error("TRT failed binding water_presence:images");
        }
        if (!ctx->setTensorAddress("water_logits", arena.d_wp_water_logits)) {
            throw std::runtime_error("TRT failed binding water_presence:water_logits");
        }
        if (!ctx->setTensorAddress("presence_logit", arena.d_wp_pres_logit)) {
            throw std::runtime_error("TRT failed binding water_presence:presence_logit");
        }
    }

    // 2. Detector: images [1,3,512,512] -> output0 [1,10,5376]
    {
        auto* ctx = det_.context.get();
        ctx->setInputShape("images", nvinfer1::Dims4{1, 3, kDetHeight, kDetWidth});
        void* in_ptr = det_.input_is_fp16 ? static_cast<void*>(arena.d_det_in_fp16) : static_cast<void*>(arena.d_det_in);
        if (!ctx->setTensorAddress("images", in_ptr)) {
            throw std::runtime_error("TRT failed binding detector:images");
        }
        const std::string& out_name = det_.output_names.empty() ? std::string("output0") : det_.output_names[0];
        if (!ctx->setTensorAddress(out_name.c_str(), arena.d_det_raw_out)) {
            throw std::runtime_error("TRT failed binding detector:" + out_name);
        }
    }

    // 3. Submergence: crops [B,4,224,224], groups [B] (int64), geom [B,5] -> logits [B,19]
    {
        auto* ctx = sub_.context.get();
        const int32_t B = (submergence_batch > 0) ? submergence_batch : kMaxObjects;
        nvinfer1::Dims grp_dims{};
        grp_dims.nbDims = 1;
        grp_dims.d[0] = B;
        nvinfer1::Dims geom_dims{};
        geom_dims.nbDims = 2;
        geom_dims.d[0] = B;
        geom_dims.d[1] = kGeomDim;

        if (!ctx->setInputShape("crops", nvinfer1::Dims4{B, 4, kRoiSize, kRoiSize})) {
            throw std::runtime_error("TRT rejected submergence:crops shape");
        }
        if (!ctx->setInputShape("groups", grp_dims)) {
            throw std::runtime_error("TRT rejected submergence:groups shape");
        }
        if (!ctx->setInputShape("geom", geom_dims)) {
            throw std::runtime_error("TRT rejected submergence:geom shape");
        }
        void* crops_ptr =
            sub_.input_is_fp16 ? static_cast<void*>(arena.d_roi_rgbm_fp16) : static_cast<void*>(arena.d_roi_rgbm);
        if (!ctx->setTensorAddress("crops", crops_ptr)) {
            throw std::runtime_error("TRT failed binding submergence:crops");
        }
        if (!ctx->setTensorAddress("groups", arena.d_groups)) {
            throw std::runtime_error("TRT failed binding submergence:groups");
        }
        if (!ctx->setTensorAddress("geom", arena.d_geom)) {
            throw std::runtime_error("TRT failed binding submergence:geom");
        }
        if (!ctx->setTensorAddress("logits", arena.d_sub_logits)) {
            throw std::runtime_error("TRT failed binding submergence:logits");
        }
    }
}

void TrtBackend::warmup(cudaStream_t stream) {
    if (!enqueue_water_presence(stream)) throw std::runtime_error("TRT warmup failed: water_presence");
    if (!enqueue_detector(stream)) throw std::runtime_error("TRT warmup failed: detector");
    if (!enqueue_submergence(stream)) throw std::runtime_error("TRT warmup failed: submergence");
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        throw std::runtime_error("cudaStreamSynchronize failed after TRT warmup");
    }
}

bool TrtBackend::enqueue_water_presence(cudaStream_t stream) {
    return wp_.context->enqueueV3(stream);
}

bool TrtBackend::enqueue_detector(cudaStream_t stream) {
    return det_.context->enqueueV3(stream);
}

bool TrtBackend::enqueue_submergence(cudaStream_t stream) {
    return sub_.context->enqueueV3(stream);
}

}  // namespace floodwatch
