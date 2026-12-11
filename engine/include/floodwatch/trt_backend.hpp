#pragma once

#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "floodwatch/device_arena.hpp"

namespace floodwatch {

class TrtLogger final : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_sev = Severity::kWARNING) : min_sev_(min_sev) {}
    void log(Severity severity, const char* msg) noexcept override;

private:
    Severity min_sev_;
};

struct TrtStageHandle {
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    bool input_is_fp16 = false;
    std::string input_name;
    std::vector<std::string> output_names;
};

// Loads the 3 TensorRT 10 FP16 engines from models_dir and binds I/O tensors directly to DeviceArena pointers.
class TrtBackend {
public:
    TrtBackend(const std::string& models_dir, const std::string& trt_lib_dir, DeviceArena& arena);
    ~TrtBackend();

    TrtBackend(const TrtBackend&) = delete;
    TrtBackend& operator=(const TrtBackend&) = delete;

    // Bind tensor addresses in all 3 execution contexts directly to DeviceArena pointers
    void bind_arena(DeviceArena& arena, int32_t submergence_batch);

    // Run 1 warmup pass on each stage outside CUDA Graph capture so TRT initializes internal state
    void warmup(cudaStream_t stream);

    // Enqueue individual TRT stages (CUDA Graph capture-safe!)
    bool enqueue_water_presence(cudaStream_t stream);
    bool enqueue_detector(cudaStream_t stream);
    bool enqueue_submergence(cudaStream_t stream);

    bool wp_input_fp16() const { return wp_.input_is_fp16; }
    bool det_input_fp16() const { return det_.input_is_fp16; }
    bool sub_input_fp16() const { return sub_.input_is_fp16; }
    int32_t trt_version() const { return trt_version_; }

private:
    void load_nvinfer_library(const std::string& trt_lib_dir);
    TrtStageHandle load_engine_file(const std::string& path);

    TrtLogger logger_;
    void* dll_handle_ = nullptr;
    int32_t trt_version_ = 0;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    TrtStageHandle wp_;
    TrtStageHandle det_;
    TrtStageHandle sub_;
};

}  // namespace floodwatch
