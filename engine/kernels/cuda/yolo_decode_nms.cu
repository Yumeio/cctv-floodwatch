#include "floodwatch/kernels.hpp"

#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

__device__ __forceinline__ float area_dev(const BBox& b) {
    return fmaxf(0.0f, b.x2 - b.x1) * fmaxf(0.0f, b.y2 - b.y1);
}

__device__ __forceinline__ float inter_dev(const BBox& a, const BBox& b) {
    const float ix1 = fmaxf(a.x1, b.x1);
    const float iy1 = fmaxf(a.y1, b.y1);
    const float ix2 = fminf(a.x2, b.x2);
    const float iy2 = fminf(a.y2, b.y2);
    return fmaxf(0.0f, ix2 - ix1) * fmaxf(0.0f, iy2 - iy1);
}

__device__ __forceinline__ float iou_dev(const BBox& a, const BBox& b) {
    const float inter = inter_dev(a, b);
    if (inter <= 0.0f) return 0.0f;
    const float uni = area_dev(a) + area_dev(b) - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

// YOLO11n 6-class layout: 0:person, 1:bicycle, 2:motorcycle, 3:car, 4:bus, 5:truck
__device__ __forceinline__ bool is_vehicle_cls(int32_t cls_id) {
    return (cls_id == 3 || cls_id == 4 || cls_id == 5);
}
__device__ __forceinline__ bool is_large_vehicle_cls(int32_t cls_id) {
    return (cls_id == 4 || cls_id == 5);
}

__global__ void yolo_zero_cand_kernel(uint32_t* __restrict__ d_cand_count) {
    if (threadIdx.x == 0) *d_cand_count = 0u;
}

// Pass 1: Warp-ballot confidence filter + un-letterbox
// Raw layout: [1, 4 + num_classes, num_anchors] (channel-major)
__global__ void yolo_filter_ballot_kernel(
    const float* __restrict__ d_raw_out,
    int32_t num_classes,
    int32_t num_anchors,
    const FrameParams* __restrict__ d_params,
    float conf_thr,
    BBox* __restrict__ d_candidates,
    uint32_t* __restrict__ d_cand_count,
    ObjectTableConst table
) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;

    bool pass = false;
    int32_t best_cls = -1;
    float best_conf = -1.0f;

    if (a < num_anchors) {
        for (int c = 0; c < num_classes; ++c) {
            const float sc = d_raw_out[static_cast<size_t>(4 + c) * num_anchors + a];
            if (sc > best_conf) {
                best_conf = sc;
                best_cls = c;
            }
        }
        pass = (best_conf >= conf_thr && best_cls >= 0);
    }

    // Warp-level stream compaction via __ballot_sync + __popc (only 1 atomicAdd per warp!)
    const unsigned active_mask = __ballot_sync(0xFFFFFFFFu, pass);
    if (active_mask == 0u) return;

    const int warp_cnt = __popc(active_mask);
    const int leader = __ffs(static_cast<int>(active_mask)) - 1;
    uint32_t base_slot = 0u;
    if (lane == leader) {
        base_slot = atomicAdd(d_cand_count, static_cast<uint32_t>(warp_cnt));
    }
    base_slot = __shfl_sync(0xFFFFFFFFu, base_slot, leader);

    if (pass) {
        const unsigned lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const uint32_t slot = base_slot + static_cast<uint32_t>(__popc(active_mask & lower_mask));
        if (slot < static_cast<uint32_t>(kMaxDetCandidates)) {
            const float cx = d_raw_out[0 * num_anchors + a];
            const float cy = d_raw_out[1 * num_anchors + a];
            const float bw = d_raw_out[2 * num_anchors + a];
            const float bh = d_raw_out[3 * num_anchors + a];

            const float pad_l = static_cast<float>(d_params->det_pad_left);
            const float pad_t = static_cast<float>(d_params->det_pad_top);
            const float inv_r = 1.0f / fmaxf(d_params->det_scale, 1e-6f);
            const float fw = static_cast<float>(d_params->width);
            const float fh = static_cast<float>(d_params->height);

            BBox box{};
            box.x1 = fminf(fmaxf((cx - 0.5f * bw - pad_l) * inv_r, 0.0f), fw);
            box.y1 = fminf(fmaxf((cy - 0.5f * bh - pad_t) * inv_r, 0.0f), fh);
            box.x2 = fminf(fmaxf((cx + 0.5f * bw - pad_l) * inv_r, 0.0f), fw);
            box.y2 = fminf(fmaxf((cy + 0.5f * bh - pad_t) * inv_r, 0.0f), fh);
            box.conf = best_conf;
            box.cls_id = best_cls;
            box.group_id = (best_cls >= 0 && best_cls < kDetNumClasses) ? table.cls_to_group[best_cls] : -1;
            box.water_contact = -1.0f;
            box.box_water_ratio = 0.5f;
            d_candidates[slot] = box;
        }
    }
}

// Pass 2: Single-CTA parallel bitonic sort + per-class NMS + dedupe + suppress_contained_vehicles + top-K
__global__ void yolo_nms_suppress_kernel(
    const BBox* __restrict__ d_candidates,
    const uint32_t* __restrict__ d_cand_count,
    const FrameParams* __restrict__ d_params,
    BBox* __restrict__ d_boxes_out,
    int32_t* __restrict__ d_num_boxes_out,
    int64_t* __restrict__ d_groups_out,
    DetectorConfig cfg
) {
    const int tid = threadIdx.x;  // 0..255

    __shared__ BBox s_box[kMaxDetCandidates];
    __shared__ float s_key[kMaxDetCandidates];
    __shared__ int32_t s_idx[kMaxDetCandidates];
    __shared__ uint8_t s_keep[kMaxDetCandidates];
    __shared__ int32_t s_M;
    __shared__ int32_t s_M_pow2;

    if (tid == 0) {
        int32_t m = static_cast<int32_t>(*d_cand_count);
        if (m > kMaxDetCandidates) m = kMaxDetCandidates;
        s_M = m;
        int32_t p2 = 1;
        while (p2 < m && p2 < kMaxDetCandidates) p2 <<= 1;
        s_M_pow2 = p2;
    }
    __syncthreads();

    const int32_t M = s_M;
    const int32_t P2 = s_M_pow2;

    if (M == 0) {
        if (tid == 0) *d_num_boxes_out = 0;
        if (tid < kMaxObjects) {
            d_groups_out[tid] = 0;
        }
        return;
    }

    // Load up to 512 candidates into shared memory (2 elements per thread)
    for (int i = tid; i < P2; i += blockDim.x) {
        s_idx[i] = i;
        if (i < M) {
            s_box[i] = d_candidates[i];
            s_key[i] = s_box[i].conf;
            s_keep[i] = 1u;
        } else {
            s_key[i] = -1e30f;
            s_keep[i] = 0u;
        }
    }
    __syncthreads();

    // Parallel Bitonic Sort descending by s_key (conf) over [0..P2)
    for (int k = 2; k <= P2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P2; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool ascending = ((i & k) != 0);
                    const float ki = s_key[i];
                    const float kj = s_key[ixj];
                    const bool swap_needed = ascending ? (ki > kj) : (ki < kj);
                    if (swap_needed) {
                        s_key[i] = kj;
                        s_key[ixj] = ki;
                        const int32_t tmp_idx = s_idx[i];
                        s_idx[i] = s_idx[ixj];
                        s_idx[ixj] = tmp_idx;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Compact sorted boxes into s_box_sorted (reuse d_candidates? No, write to second shared array or in-place via perm)
    // Since M <= 512, copy via s_keep/s_box sequentially? Better: keep a sorted BBox copy in shared!
    // Wait: 512 * 48 bytes = 24 KB. Two arrays = 48 KB (tight). Instead, index through s_idx[rank]!
    // s_idx[0..M-1] is already sorted in descending order of confidence!

    // Step 1: Per-class NMS (nms_iou) + intra-class dedupe (dedupe_iou)
    // Note: since per-class NMS runs first with nms_iou (0.45) and dedupe runs with dedupe_iou (0.55 >= 0.45),
    // any two same-class boxes with IoU >= min(nms_iou, dedupe_iou) are suppressed (exact match to OpenCV NMSBoxes + dedupe_detections!).
    const float eff_iou = fminf(cfg.nms_iou, cfg.dedupe_iou);
    for (int r = 0; r < M; ++r) {
        if (s_keep[r] == 0u) continue;
        const BBox ref = s_box[s_idx[r]];
        for (int o = r + 1 + tid; o < M; o += blockDim.x) {
            if (s_keep[o]) {
                const BBox cand = s_box[s_idx[o]];
                if (cand.cls_id == ref.cls_id && iou_dev(ref, cand) >= eff_iou) {
                    s_keep[o] = 0u;
                }
            }
        }
        __syncthreads();
    }

    // Step 2: suppress_contained_vehicles (exact match to src/floodwatch/runtime/evidence.py lines 122-164)
    // Evaluate in parallel across surviving candidates (each thread checks one candidate `i` against all surviving `j`).
    __shared__ uint8_t s_veh_drop[kMaxDetCandidates];
    for (int r = tid; r < M; r += blockDim.x) {
        uint8_t drop = 0u;
        if (s_keep[r]) {
            const BBox small = s_box[s_idx[r]];
            if (is_vehicle_cls(small.cls_id)) {
                const float area_s = area_dev(small);
                if (area_s <= 0.0f) {
                    drop = 1u;
                } else {
                    const float conf_s = small.conf;
                    for (int j = 0; j < M; ++j) {
                        if (j == r || !s_keep[j]) continue;
                        const BBox large = s_box[s_idx[j]];
                        if (!is_vehicle_cls(large.cls_id)) continue;
                        const float area_l = area_dev(large);
                        if (area_l <= 0.0f) continue;
                        const float conf_l = large.conf;

                        // Cross-class duplicate box on same physical vehicle
                        if (small.cls_id != large.cls_id && iou_dev(small, large) >= cfg.vehicle_cross_class_iou) {
                            if (is_large_vehicle_cls(large.cls_id) && small.cls_id == 3 &&
                                conf_l >= 0.45f && (conf_s - conf_l) <= 0.35f) {
                                drop = 1u;
                                break;
                            }
                            if ((!is_large_vehicle_cls(small.cls_id) || is_large_vehicle_cls(large.cls_id)) &&
                                conf_l > conf_s) {
                                drop = 1u;
                                break;
                            }
                        }
                        if (area_l <= 1.15f * area_s || area_s >= 0.78f * area_l) continue;
                        const bool allow_cab_override =
                            (small.cls_id == 3) && is_large_vehicle_cls(large.cls_id) && (conf_l >= conf_s - 0.15f);
                        if (conf_l < conf_s && !allow_cab_override) continue;
                        const float inter = inter_dev(small, large);
                        if (inter / area_s >= cfg.vehicle_containment_ratio) {
                            drop = 1u;
                            break;
                        }
                    }
                }
            }
        }
        s_veh_drop[r] = drop;
    }
    __syncthreads();

    // Step 3: Filter min_box_width_px / min_box_height_px, compute initial weight, pick top-K <= max_objects
    if (tid == 0) {
        const float Hf = fmaxf(static_cast<float>(d_params->height), 1.0f);
        int32_t kept_ranks[kMaxDetCandidates];
        float kept_weights[kMaxDetCandidates];
        int32_t n_kept = 0;

        for (int r = 0; r < M; ++r) {
            if (!s_keep[r] || s_veh_drop[r]) continue;
            const BBox& b = s_box[s_idx[r]];
            const float bw = b.x2 - b.x1;
            const float bh = b.y2 - b.y1;
            if (bw < cfg.min_box_width_px || bh < cfg.min_box_height_px) continue;
            if (b.group_id < 0 || b.group_id >= kNumGroups) continue;

            const float conf = fminf(fmaxf(b.conf, 1e-3f), 1.0f);
            const float size_term = fminf(fmaxf(bh, 1.0f) / Hf, 1.0f);
            const float trust = cfg.group_trust[b.group_id];
            const float w = powf(conf, cfg.conf_power) * powf(size_term, cfg.size_power) * trust;

            kept_ranks[n_kept] = s_idx[r];
            kept_weights[n_kept] = fmaxf(w, 1e-9f);
            n_kept++;
        }

        const int32_t limit = (cfg.max_objects > 0 && cfg.max_objects <= kMaxObjects)
                                  ? cfg.max_objects
                                  : kMaxObjects;
        const int32_t out_n = (n_kept < limit) ? n_kept : limit;

        // Partial selection sort for top `out_n` (out_n <= 12) by descending weight (when size filter active)
        // When min_box_width_px == 0 && min_box_height_px == 0 (raw detector mode), keep descending conf order
        const bool sort_by_weight = (cfg.min_box_width_px > 0.0f || cfg.min_box_height_px > 0.0f);
        for (int i = 0; i < out_n; ++i) {
            int best = i;
            if (sort_by_weight) {
                for (int j = i + 1; j < n_kept; ++j) {
                    if (kept_weights[j] > kept_weights[best]) best = j;
                }
                if (best != i) {
                    const int32_t tr = kept_ranks[i];
                    kept_ranks[i] = kept_ranks[best];
                    kept_ranks[best] = tr;
                    const float tw = kept_weights[i];
                    kept_weights[i] = kept_weights[best];
                    kept_weights[best] = tw;
                }
            }
            BBox out_b = s_box[kept_ranks[i]];
            out_b.weight = kept_weights[i];
            d_boxes_out[i] = out_b;
            d_groups_out[i] = static_cast<int64_t>(out_b.group_id);
        }
        for (int i = out_n; i < kMaxObjects; ++i) {
            d_groups_out[i] = 0;
        }
        *d_num_boxes_out = out_n;
    }
}

}  // namespace

void launch_yolo_decode_nms(
    const float* d_raw_out,
    int32_t num_classes,
    int32_t num_anchors,
    const FrameParams* d_params,
    BBox* d_candidates,
    uint32_t* d_cand_count,
    BBox* d_boxes_out,
    int32_t* d_num_boxes_out,
    int64_t* d_groups_out,
    const DetectorConfig& det_cfg,
    const ObjectTableConst& table,
    cudaStream_t stream
) {
    yolo_zero_cand_kernel<<<1, 1, 0, stream>>>(d_cand_count);
    const int threads = 256;
    const int blocks = (num_anchors + threads - 1) / threads;
    yolo_filter_ballot_kernel<<<blocks, threads, 0, stream>>>(
        d_raw_out, num_classes, num_anchors, d_params, det_cfg.conf_threshold,
        d_candidates, d_cand_count, table
    );
    yolo_nms_suppress_kernel<<<1, 256, 0, stream>>>(
        d_candidates, d_cand_count, d_params, d_boxes_out, d_num_boxes_out, d_groups_out, det_cfg
    );
}

}  // namespace floodwatch::kernels
