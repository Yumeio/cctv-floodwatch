#include "floodwatch/flood_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "floodwatch/kernels.hpp"

namespace floodwatch {

namespace {

inline void check_cuda_fe(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// TemporalTracker (C++20 port of TemporalDepthFilter + LevelHysteresis)
// ---------------------------------------------------------------------------

TemporalTracker::TemporalTracker(const TemporalConfigCpp& cfg, const ObjectTableConst& table)
    : cfg_(cfg), table_(table) {}

void TemporalTracker::reset() {
    window_.clear();
    has_last_smoothed_ = false;
    last_smoothed_ = 0.0f;
    active_level_ = -1;
}

int32_t TemporalTracker::level_of_cm(float cm) const {
    if (cm <= table_.level_upper_edges_cm[0]) return 0;
    for (int32_t i = 1; i < kNumLevels - 1; ++i) {
        if (cm <= table_.level_upper_edges_cm[i]) return i;
    }
    return kNumLevels - 1;
}

void TemporalTracker::update(
    bool has_depth,
    float raw_cm,
    bool is_flooded,
    double t_sec,
    float& out_smoothed_cm,
    int32_t& out_display_lvl
) {
    if (has_last_t_ && (t_sec - last_t_) > static_cast<double>(cfg_.max_gap_s)) {
        reset();
    }

    if (!has_depth) {
        if (t_sec >= 0.0) {
            last_t_ = t_sec;
            has_last_t_ = true;
        }
        if (!is_flooded) {
            active_level_ = 0;
            out_display_lvl = 0;
        } else {
            out_display_lvl = (active_level_ < 0) ? 0 : active_level_;
        }
        out_smoothed_cm = 0.0f;
        return;
    }

    float val = (raw_cm > 0.0f) ? raw_cm : 0.0f;
    if (!cfg_.moving_camera && has_last_smoothed_ && has_last_t_ && t_sec > last_t_) {
        const float max_delta = cfg_.max_rate_cm_per_s * static_cast<float>(t_sec - last_t_);
        val = std::clamp(val, last_smoothed_ - max_delta, last_smoothed_ + max_delta);
    }

    const size_t max_win = static_cast<size_t>(cfg_.window_size > 0 ? cfg_.window_size : 1);
    window_.push_back(val);
    while (window_.size() > max_win) window_.pop_front();

    std::vector<float> tmp(window_.begin(), window_.end());
    std::sort(tmp.begin(), tmp.end());
    float smoothed = 0.0f;
    const size_t n = tmp.size();
    if (n % 2 == 1) {
        smoothed = tmp[n / 2];
    } else {
        smoothed = 0.5f * (tmp[n / 2 - 1] + tmp[n / 2]);
    }
    smoothed = std::round(smoothed * 100.0f) * 0.01f;
    last_smoothed_ = smoothed;
    has_last_smoothed_ = true;
    last_t_ = t_sec;
    has_last_t_ = true;
    out_smoothed_cm = smoothed;

    // Level hysteresis
    if (!is_flooded || smoothed <= 0.0f) {
        active_level_ = 0;
        out_display_lvl = 0;
        return;
    }
    const int32_t raw_lvl = level_of_cm(smoothed);
    if (active_level_ < 0) {
        active_level_ = raw_lvl;
        out_display_lvl = raw_lvl;
        return;
    }
    int32_t cur = active_level_;
    if (raw_lvl > cur) {
        const float edge = (cur < kNumLevels - 1) ? table_.level_upper_edges_cm[cur]
                                                  : table_.level_upper_edges_cm[kNumLevels - 2];
        const float req = (cur == 0) ? 0.0f : (edge + cfg_.hysteresis_cm);
        if (smoothed > req) cur = raw_lvl;
    } else if (raw_lvl < cur) {
        const float lower_edge = table_.level_upper_edges_cm[cur - 1];
        const float req = std::max(0.0f, lower_edge - cfg_.hysteresis_cm);
        if (smoothed <= req) cur = raw_lvl;
    }
    active_level_ = cur;
    out_display_lvl = cur;
}

// ---------------------------------------------------------------------------
// FloodEngine (Dual CUDA Graph Orchestrator)
// ---------------------------------------------------------------------------

FloodEngine::FloodEngine(const EngineConfig& cfg)
    : cfg_(cfg),
      arena_(ArenaConfig{
          cfg.max_frame_width,
          cfg.max_frame_height,
          4,
          kMaxObjects,
          kMaxDetCandidates,
          cfg.device_id,
      }),
      trt_(cfg.models_dir, cfg.trt_lib_dir, arena_),
      temporal_(cfg.temporal_cfg, cfg.table) {
    check_cuda_fe(cudaSetDevice(cfg_.device_id), "cudaSetDevice");
    check_cuda_fe(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    check_cuda_fe(cudaEventCreate(&ev_start_), "cudaEventCreate(start)");
    check_cuda_fe(cudaEventCreate(&ev_after_a_), "cudaEventCreate(after_a)");
    check_cuda_fe(cudaEventCreate(&ev_after_b_), "cudaEventCreate(after_b)");

    cfg_.rule_cfg.early_exit_enabled = cfg_.enable_early_exit ? 1 : 0;
    cfg_.roi_cfg.out_fp16 = trt_.sub_input_fp16() ? 1 : 0;
    cfg_.fusion_cfg.input_is_logits = 1;

    // Upload CDF basis tables with configured ObjectTableConst
    arena_.upload_cdf_basis(cfg_.table, stream_);

    // Seed valid dummy FrameParams for warmup & graph capture
    *arena_.h_frame_params = make_frame_params(640, 480, 3, 640 * 3, 0);
    check_cuda_fe(
        cudaMemcpyAsync(arena_.d_frame_params, arena_.h_frame_params, sizeof(FrameParams), cudaMemcpyHostToDevice, stream_),
        "H2D(warmup_frame_params)"
    );

    // Warmup all 3 TRT contexts once outside capture (required by TensorRT before CUDA Graph capture)
    trt_.warmup(stream_);

    if (cfg_.enable_cuda_graphs) {
        capture_dual_graphs();
    }
}

FloodEngine::~FloodEngine() {
    if (graph_b_exec_) cudaGraphExecDestroy(graph_b_exec_);
    if (graph_b_) cudaGraphDestroy(graph_b_);
    if (graph_a_exec_) cudaGraphExecDestroy(graph_a_exec_);
    if (graph_a_) cudaGraphDestroy(graph_a_);
    if (ev_after_b_) cudaEventDestroy(ev_after_b_);
    if (ev_after_a_) cudaEventDestroy(ev_after_a_);
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (stream_) cudaStreamDestroy(stream_);
}

void FloodEngine::run_graph_a_eager() {
    // Graph A (Dry/Gate Path): -> -> TRT(water_presence) -> -> D2H(quality, water_post)
    kernels::launch_quality_gate(
        arena_.d_frame_in, arena_.d_frame_params, arena_.d_quality_acc, arena_.d_quality_out, cfg_.quality_cfg, stream_
    );
    kernels::launch_preprocess_wp(
        arena_.d_frame_in, arena_.d_frame_params, arena_.d_wp_in, arena_.d_wp_in_fp16, trt_.wp_input_fp16(), stream_
    );
    if (!trt_.enqueue_water_presence(stream_)) {
        throw std::runtime_error("TRT enqueue_water_presence failed");
    }
    kernels::launch_water_post(
        arena_.d_wp_water_logits, arena_.d_wp_pres_logit, kWpHeight, kWpWidth,
        arena_.d_water_mask, arena_.d_water_count, arena_.d_water_post_out, cfg_.rule_cfg, stream_
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.h_quality_out, arena_.d_quality_out, sizeof(QualityStats), cudaMemcpyDeviceToHost, stream_),
        "D2H(quality)"
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.h_water_post_out, arena_.d_water_post_out, sizeof(WaterPostOut), cudaMemcpyDeviceToHost, stream_),
        "D2H(water_post)"
    );
}

void FloodEngine::run_graph_b_eager() {
    // Graph B (Wet Full Path): -> TRT(detector) -> -> -> TRT(submergence, B=12) -> -> D2H
    kernels::launch_preprocess_det(
        arena_.d_frame_in, arena_.d_frame_params, arena_.d_det_in, arena_.d_det_in_fp16, trt_.det_input_fp16(), stream_
    );
    if (!trt_.enqueue_detector(stream_)) {
        throw std::runtime_error("TRT enqueue_detector failed");
    }
    kernels::launch_yolo_decode_nms(
        arena_.d_det_raw_out, kDetNumClasses, kDetAnchors, arena_.d_frame_params,
        arena_.d_det_candidates, arena_.d_det_cand_count, arena_.d_boxes, arena_.d_num_boxes, arena_.d_groups,
        cfg_.det_cfg, cfg_.table, stream_
    );
    kernels::launch_roi_rgbm_geom(
        arena_.d_frame_in, arena_.d_water_mask, arena_.d_frame_params,
        arena_.d_boxes, arena_.d_num_boxes, kMaxObjects,
        arena_.d_roi_rgbm, arena_.d_roi_rgbm_fp16, arena_.d_geom, cfg_.roi_cfg, stream_
    );
    if (!trt_.enqueue_submergence(stream_)) {
        throw std::runtime_error("TRT enqueue_submergence failed");
    }
    kernels::launch_depth_fusion(
        arena_.d_sub_logits, arena_.d_boxes, arena_.d_num_boxes, arena_.d_frame_params,
        arena_.d_water_post_out, arena_.d_cdf_basis, arena_.d_cdf_basis_large,
        arena_.d_depth_out, cfg_.fusion_cfg, cfg_.table, stream_
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.h_depth_out, arena_.d_depth_out, sizeof(DepthEstimate), cudaMemcpyDeviceToHost, stream_),
        "D2H(depth_out)"
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.h_boxes, arena_.d_boxes, static_cast<size_t>(kMaxObjects) * sizeof(BBox), cudaMemcpyDeviceToHost, stream_),
        "D2H(boxes)"
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.h_num_boxes, arena_.d_num_boxes, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_),
        "D2H(num_boxes)"
    );
}

void FloodEngine::capture_dual_graphs() {
    // Capture Graph A (Dry/Gate Path)
    check_cuda_fe(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCapture(GraphA)");
    run_graph_a_eager();
    check_cuda_fe(cudaStreamEndCapture(stream_, &graph_a_), "EndCapture(GraphA)");
    check_cuda_fe(cudaGraphInstantiate(&graph_a_exec_, graph_a_, nullptr, nullptr, 0), "Instantiate(GraphA)");

    // Capture Graph B (Wet Full Path)
    check_cuda_fe(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCapture(GraphB)");
    run_graph_b_eager();
    check_cuda_fe(cudaStreamEndCapture(stream_, &graph_b_), "EndCapture(GraphB)");
    check_cuda_fe(cudaGraphInstantiate(&graph_b_exec_, graph_b_, nullptr, nullptr, 0), "Instantiate(GraphB)");

    graphs_captured_ = true;
}

void FloodEngine::reset_temporal() {
    temporal_.reset();
}

FloodResult FloodEngine::process_frame(const FrameView& frame, double t_sec) {
    FloodResult res{};
    if (!frame.data || frame.width <= 0 || frame.height <= 0) {
        res.quality.flags = kQFlagDecodeFailed;
        res.quality.hard_reject = 1;
        res.abstained = 1;
        res.abstain_reason = 1;
        return res;
    }

    const int32_t pitch = (frame.pitch > 0) ? frame.pitch : (frame.width * frame.channels);
    const size_t nbytes = static_cast<size_t>(pitch) * static_cast<size_t>(frame.height);
    if (nbytes > arena_.max_frame_bytes()) {
        throw std::runtime_error("Input frame exceeds DeviceArena max_frame_bytes");
    }

    // Copy to pinned staging + async H2D (0 cudaMalloc / cudaFree!)
    std::memcpy(arena_.h_frame_staging, frame.data, nbytes);
    *arena_.h_frame_params = make_frame_params(frame.width, frame.height, frame.channels, pitch, frame.is_bgr);

    check_cuda_fe(cudaEventRecord(ev_start_, stream_), "EventRecord(start)");
    check_cuda_fe(
        cudaMemcpyAsync(arena_.d_frame_in, arena_.h_frame_staging, nbytes, cudaMemcpyHostToDevice, stream_),
        "H2D(frame)"
    );
    check_cuda_fe(
        cudaMemcpyAsync(arena_.d_frame_params, arena_.h_frame_params, sizeof(FrameParams), cudaMemcpyHostToDevice, stream_),
        "H2D(frame_params)"
    );

    // Execute Graph A (quality_gate -> preprocess_wp -> TRT(water_presence) -> water_post)
    if (graphs_captured_) {
        check_cuda_fe(cudaGraphLaunch(graph_a_exec_, stream_), "GraphLaunch(A)");
    } else {
        run_graph_a_eager();
    }
    check_cuda_fe(cudaEventRecord(ev_after_a_, stream_), "EventRecord(after_a)");
    check_cuda_fe(cudaStreamSynchronize(stream_), "StreamSync(A)");

    float ms_a = 0.0f;
    cudaEventElapsedTime(&ms_a, ev_start_, ev_after_a_);
    res.graph_a_ms = ms_a;
    res.quality = *arena_.h_quality_out;
    res.water = *arena_.h_water_post_out;

    // 1. Quality hard reject -> abstain
    if (res.quality.hard_reject) {
        res.abstained = 1;
        res.abstain_reason = 1;
        res.total_ms = ms_a;
        return res;
    }

    // 2. Dry-frame early exit -> skip Graph B completely!
    if (cfg_.enable_early_exit && res.water.early_exit_flag) {
        res.is_flooded = 0;
        res.early_exit = 1;
        res.level_id = 0;
        res.display_level_id = 0;
        res.total_ms = ms_a;
        if (cfg_.enable_temporal) {
            temporal_.update(false, 0.0f, false, t_sec, res.smoothed_cm, res.display_level_id);
        }
        return res;
    }

    // 3. Execute Graph B (preprocess_det -> TRT(detector) -> yolo_decode_nms -> roi_rgbm_geom -> TRT(submergence) -> depth_fusion)
    if (graphs_captured_) {
        check_cuda_fe(cudaGraphLaunch(graph_b_exec_, stream_), "GraphLaunch(B)");
    } else {
        run_graph_b_eager();
    }
    check_cuda_fe(cudaEventRecord(ev_after_b_, stream_), "EventRecord(after_b)");
    check_cuda_fe(cudaStreamSynchronize(stream_), "StreamSync(B)");

    float ms_b = 0.0f;
    float ms_tot = 0.0f;
    cudaEventElapsedTime(&ms_b, ev_after_a_, ev_after_b_);
    cudaEventElapsedTime(&ms_tot, ev_start_, ev_after_b_);
    res.graph_b_ms = ms_b;
    res.total_ms = ms_tot;

    res.depth = *arena_.h_depth_out;
    res.num_boxes = *arena_.h_num_boxes;
    if (res.num_boxes > 0) {
        const int32_t nb = std::min(res.num_boxes, kMaxObjects);
        std::memcpy(res.boxes, arena_.h_boxes, static_cast<size_t>(nb) * sizeof(BBox));
    }

    // Two-signal flood decision + water_object_override (mirrors analyzer.py lines 622-637)
    bool flooded = (res.water.is_flooded != 0);
    if (!flooded && res.depth.water_object_override) {
        flooded = true;
        res.water.is_flooded = 1;
        res.water.flood_score = res.water.water_fraction;
        res.water.conflict = 1;
    }
    res.is_flooded = flooded ? 1 : 0;

    if (!flooded) {
        res.level_id = 0;
        res.display_level_id = 0;
        res.has_depth = 0;
    } else if (!res.depth.valid) {
        res.abstained = 1;
        res.abstain_reason = 2;  // no_reference_object
        res.has_depth = 0;
    } else {
        res.has_depth = 1;
        res.estimate_cm = res.depth.p50_cm;
        res.level_id = res.depth.level_id;
        res.display_level_id = res.level_id;
    }

    if (cfg_.enable_temporal) {
        temporal_.update(
            res.has_depth != 0,
            res.estimate_cm,
            res.is_flooded != 0,
            t_sec,
            res.smoothed_cm,
            res.display_level_id
        );
    } else {
        res.smoothed_cm = res.estimate_cm;
    }
    return res;
}

}  // namespace floodwatch
