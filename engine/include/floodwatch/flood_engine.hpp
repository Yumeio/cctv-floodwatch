#pragma once

#include <cuda_runtime.h>

#include <deque>
#include <memory>
#include <string>

#include "floodwatch/device_arena.hpp"
#include "floodwatch/trt_backend.hpp"
#include "floodwatch/types.hpp"

namespace floodwatch {

struct EngineConfig {
    std::string models_dir = "models/v21_edge";
    std::string trt_lib_dir = "";
    int32_t device_id = 0;
    int32_t max_frame_width = 3840;
    int32_t max_frame_height = 2160;
    bool enable_early_exit = true;
    bool enable_cuda_graphs = true;
    bool enable_temporal = false;
    QualityConfig quality_cfg{};
    FloodRuleConfig rule_cfg{};
    DetectorConfig det_cfg{};
    RoiGeomConfig roi_cfg{};
    DepthFusionConfig fusion_cfg{};
    ObjectTableConst table{};
    TemporalConfigCpp temporal_cfg{};
};

// Host-side temporal smoother + level hysteresis mirroring src/floodwatch/runtime/temporal.py
class TemporalTracker {
public:
    TemporalTracker(const TemporalConfigCpp& cfg, const ObjectTableConst& table);
    void reset();
    void update(bool has_depth, float raw_cm, bool is_flooded, double t_sec, float& out_smoothed_cm, int32_t& out_display_lvl);

private:
    int32_t level_of_cm(float cm) const;

    TemporalConfigCpp cfg_;
    ObjectTableConst table_;
    std::deque<float> window_;
    bool has_last_smoothed_ = false;
    float last_smoothed_ = 0.0f;
    bool has_last_t_ = false;
    double last_t_ = 0.0;
    int32_t active_level_ = -1;
};

// Online Edge Inference Engine: Single-Slab DeviceArena + TensorRT 10 + Dual CUDA Graphs (Graph A / Graph B)
class FloodEngine {
public:
    explicit FloodEngine(const EngineConfig& cfg);
    ~FloodEngine();

    FloodEngine(const FloodEngine&) = delete;
    FloodEngine& operator=(const FloodEngine&) = delete;

    FloodResult process_frame(const FrameView& frame, double t_sec = 0.0);
    void reset_temporal();

    const DeviceArena& arena() const { return arena_; }
    bool cuda_graphs_active() const { return graphs_captured_; }
    int32_t trt_version() const { return trt_.trt_version(); }

private:
    void capture_dual_graphs();
    void run_graph_a_eager();
    void run_graph_b_eager();

    EngineConfig cfg_;
    DeviceArena arena_;
    TrtBackend trt_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_after_a_ = nullptr;
    cudaEvent_t ev_after_b_ = nullptr;

    // Dual CUDA Graphs
    cudaGraph_t graph_a_ = nullptr;
    cudaGraphExec_t graph_a_exec_ = nullptr;
    cudaGraph_t graph_b_ = nullptr;
    cudaGraphExec_t graph_b_exec_ = nullptr;
    bool graphs_captured_ = false;

    TemporalTracker temporal_;
};

}  // namespace floodwatch
