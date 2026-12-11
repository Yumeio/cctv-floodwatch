#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "floodwatch/types.hpp"

namespace floodwatch {

struct ArenaConfig {
    int32_t max_frame_width = 3840;
    int32_t max_frame_height = 2160;
    int32_t max_frame_channels = 4;
    int32_t max_objects = kMaxObjects;
    int32_t max_det_candidates = kMaxDetCandidates;
    int32_t device_id = 0;
};

// Single-slab zero-allocation GPU memory arena + pinned host staging slab.
// Performs exactly 1 cudaMalloc and 1 cudaHostAlloc at construction; 0 allocations in hot loop.
class DeviceArena {
public:
    explicit DeviceArena(const ArenaConfig& cfg = ArenaConfig{});
    ~DeviceArena();

    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    // Upload precomputed analytical CDF basis tables for all groups (z_max=250 & z_max=435)
    void upload_cdf_basis(const ObjectTableConst& table, cudaStream_t stream = nullptr);

    // Total sizes & allocation stats
    size_t device_bytes() const { return device_bytes_; }
    size_t host_pinned_bytes() const { return host_bytes_; }
    size_t max_frame_bytes() const { return max_frame_bytes_; }
    int32_t device_id() const { return cfg_.device_id; }
    int32_t malloc_count() const { return malloc_count_; }

    // --- Device tensor pointers (256-byte aligned within single slab) ---
    uint8_t* d_frame_in = nullptr;            // [max_frame_bytes]
    FrameParams* d_frame_params = nullptr;    // [1]

    // (quality gate)
    double* d_quality_acc = nullptr;          // [8]: sum_g, sum_g2, sum_lap, sum_lap2, dark_cnt, edge_cnt, valid_cnt, total_cnt
    QualityStats* d_quality_out = nullptr;    // [1]

    // preprocess_wp / TRT(water_presence) / water_post
    float* d_wp_in = nullptr;                 // [1, 3, 384, 384] FP32
    __half* d_wp_in_fp16 = nullptr;           // [1, 3, 384, 384] FP16
    float* d_wp_water_logits = nullptr;       // [1, 1, 384, 384] FP32
    float* d_wp_pres_logit = nullptr;         // [1] FP32
    uint8_t* d_water_mask = nullptr;          // [384, 384] uint8
    uint32_t* d_water_count = nullptr;        // [1] uint32
    WaterPostOut* d_water_post_out = nullptr; // [1]

    // preprocess_det / TRT(detector) / yolo_decode_nms
    float* d_det_in = nullptr;                // [1, 3, 512, 512] FP32
    __half* d_det_in_fp16 = nullptr;          // [1, 3, 512, 512] FP16
    float* d_det_raw_out = nullptr;           // [1, 10, 5376] FP32
    BBox* d_det_candidates = nullptr;         // [max_det_candidates]
    uint32_t* d_det_cand_count = nullptr;     // [1]
    BBox* d_boxes = nullptr;                  // [max_objects]
    int32_t* d_num_boxes = nullptr;           // [1]
    int64_t* d_groups = nullptr;              // [max_objects] int64 (TRT submergence input)

    // roi_rgbm_geom / TRT(submergence) / depth_fusion
    float* d_roi_rgbm = nullptr;              // [max_objects, 4, 224, 224] FP32
    __half* d_roi_rgbm_fp16 = nullptr;        // [max_objects, 4, 224, 224] FP16
    float* d_geom = nullptr;                  // [max_objects, 5] FP32
    float* d_sub_logits = nullptr;            // [max_objects, 19] FP32
    float* d_probs = nullptr;                 // [max_objects, 19] FP32
    float* d_cdf_basis = nullptr;             // [kNumGroups, kNumBins, kCdfGridSize] (z_max = 250)
    float* d_cdf_basis_large = nullptr;       // [kNumGroups, kNumBins, kCdfGridSize] (z_max = 435)
    DepthEstimate* d_depth_out = nullptr;     // [1]

    // --- Host pinned buffers for async D2H/H2D inside CUDA Graphs ---
    FrameParams* h_frame_params = nullptr;
    QualityStats* h_quality_out = nullptr;
    WaterPostOut* h_water_post_out = nullptr;
    DepthEstimate* h_depth_out = nullptr;
    BBox* h_boxes = nullptr;
    int32_t* h_num_boxes = nullptr;
    uint8_t* h_frame_staging = nullptr;       // Pinned host staging buffer for zero-overhead H2D

private:
    static constexpr size_t kAlign = 256;
    static size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

    ArenaConfig cfg_;
    uint8_t* device_slab_ = nullptr;
    uint8_t* host_slab_ = nullptr;
    size_t device_bytes_ = 0;
    size_t host_bytes_ = 0;
    size_t max_frame_bytes_ = 0;
    int32_t malloc_count_ = 0;
};

}  // namespace floodwatch
