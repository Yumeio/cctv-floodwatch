#include "floodwatch/kernels.hpp"

#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

__device__ __forceinline__ float box_area_dev(const BBox& b) {
    return fmaxf(0.0f, b.x2 - b.x1) * fmaxf(0.0f, b.y2 - b.y1);
}

__device__ __forceinline__ float inter_area_dev(const BBox& a, const BBox& b) {
    const float ix1 = fmaxf(a.x1, b.x1);
    const float iy1 = fmaxf(a.y1, b.y1);
    const float ix2 = fminf(a.x2, b.x2);
    const float iy2 = fminf(a.y2, b.y2);
    return fmaxf(0.0f, ix2 - ix1) * fmaxf(0.0f, iy2 - iy1);
}

// Warp-parallel linear interpolation on a monotone 256-entry CDF in shared memory.
// Mirrors numpy.interp(q, cdf, z_grid) with plateau-safe midpoint averaging:
//   0.5 * (interp(max(q - eps, 0)) + interp(min(q + eps, 1)))
// Must be called collectively by warp 0 (lanes 0..31).
__device__ __forceinline__ double warp_interp_one(const float* s_cdf, double z_max, double q) {
    const int lane = threadIdx.x & 31;
    const double dz = z_max / static_cast<double>(kCdfGridSize - 1);

    if (q <= static_cast<double>(s_cdf[0])) return 0.0;
    if (q >= static_cast<double>(s_cdf[kCdfGridSize - 1])) return z_max;

    // Find the first index hi in [0, 255] where s_cdf[hi] > q using 8 warp ballots (8 * 32 = 256).
    int hi = kCdfGridSize - 1;
    #pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int idx = chunk * 32 + lane;
        const bool gt = static_cast<double>(s_cdf[idx]) > q;
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, gt);
        if (mask != 0u) {
            hi = chunk * 32 + (__ffs(static_cast<int>(mask)) - 1);
            break;
        }
    }
    if (hi <= 0) return 0.0;
    const int lo = hi - 1;
    const double c_lo = static_cast<double>(s_cdf[lo]);
    const double c_hi = static_cast<double>(s_cdf[hi]);
    const double z_lo = dz * static_cast<double>(lo);
    const double z_hi = dz * static_cast<double>(hi);
    const double denom = c_hi - c_lo;
    if (denom <= 1e-12) return z_lo;
    const double t = (q - c_lo) / denom;
    return z_lo + t * (z_hi - z_lo);
}

__device__ __forceinline__ float warp_invert_quantile(const float* s_cdf, double z_max, double q) {
    // Use 1e-6 plateau guard for float32 CDF entries (matches 1e-9 on float64 plateaus)
    const double eps = 1e-6;
    const double q_lo = fmax(q - eps, 0.0);
    const double q_hi = fmin(q + eps, 1.0);
    const double v_lo = warp_interp_one(s_cdf, z_max, q_lo);
    const double v_hi = warp_interp_one(s_cdf, z_max, q_hi);
    return static_cast<float>(0.5 * (v_lo + v_hi));
}

__device__ __forceinline__ int32_t level_of_cm_dev(float cm, const ObjectTableConst& table) {
    if (cm <= table.level_upper_edges_cm[0]) return 0;
    #pragma unroll
    for (int i = 1; i < kNumLevels - 1; ++i) {
        if (cm <= table.level_upper_edges_cm[i]) return i;
    }
    return kNumLevels - 1;
}

__global__ void depth_fusion_kernel(
    const float* __restrict__ d_probs_or_logits,
    const BBox* __restrict__ d_boxes,
    const int32_t* __restrict__ d_num_boxes_ptr,
    int32_t num_boxes_direct,
    const FrameParams* __restrict__ d_params_ptr,
    int32_t frame_w_direct,
    int32_t frame_h_direct,
    const WaterPostOut* __restrict__ d_water_post_ptr,
    float wf_direct,
    int32_t is_flooded_direct,
    const float* __restrict__ d_cdf_basis_250,
    const float* __restrict__ d_cdf_basis_435,
    DepthEstimate* __restrict__ d_out,
    DepthFusionConfig cfg,
    ObjectTableConst table
) {
    const int tid = threadIdx.x;  // 0..255 (1 thread per CDF grid point)

    // Shared memory layout:
    //   s_basis[19][256]  = 19,456 bytes (active group's analytical CDF basis)
    //   s_probs[12][19]   =    912 bytes (normalized probabilities per object)
    //   s_cdf[256]        =  1,024 bytes (scratch / mixture CDF)
    //   s_boxes[12]       =    576 bytes (cached boxes)
    //   scalars           =   ~512 bytes
    // Total ~22.5 KB -> easily fits in 48 KB default shared memory with 100% L1 residency.
    __shared__ float s_basis[kNumBins][kCdfGridSize];
    __shared__ float s_probs[kMaxObjects][kNumBins];
    __shared__ float s_cdf[kCdfGridSize];
    __shared__ BBox s_boxes[kMaxObjects];
    __shared__ float s_obj_p10[kMaxObjects];
    __shared__ float s_obj_p50[kMaxObjects];
    __shared__ float s_obj_p90[kMaxObjects];
    __shared__ float s_obj_w[kMaxObjects];
    __shared__ int32_t s_obj_kept[kMaxObjects];
    __shared__ uint32_t s_obj_flags[kMaxObjects];
    __shared__ int32_t s_meta[4];  // [0]=N, [1]=W, [2]=H, [3]=is_flooded
    __shared__ float s_wf;
    __shared__ float s_mix_q[3];   // p10, p50, p90

    if (tid == 0) {
        int32_t n = (d_num_boxes_ptr != nullptr) ? *d_num_boxes_ptr : num_boxes_direct;
        if (n < 0) n = 0;
        if (n > kMaxObjects) n = kMaxObjects;
        s_meta[0] = n;
        s_meta[1] = (d_params_ptr != nullptr) ? d_params_ptr->width : frame_w_direct;
        s_meta[2] = (d_params_ptr != nullptr) ? d_params_ptr->height : frame_h_direct;
        s_meta[3] = (d_water_post_ptr != nullptr) ? d_water_post_ptr->is_flooded : is_flooded_direct;
        s_wf = (d_water_post_ptr != nullptr) ? d_water_post_ptr->water_fraction : wf_direct;
    }
    __syncthreads();

    const int32_t N = s_meta[0];
    const int32_t W = s_meta[1];
    const int32_t H = s_meta[2];
    const int32_t is_flooded_in = s_meta[3];
    const float water_fraction = s_wf;

    // Fast path for N == 0
    if (N == 0) {
        if (tid == 0) {
            DepthEstimate out{};
            out.valid = 0;
            out.n_evidence = 0;
            out.n_dropped = 0;
            out.level_id = 0;
            *d_out = out;
        }
        return;
    }

    // Load boxes and normalize/softmax probs in parallel across objects
    if (tid < N) {
        s_boxes[tid] = d_boxes[tid];
        s_obj_kept[tid] = 0;
        s_obj_flags[tid] = s_boxes[tid].flags;
        s_obj_w[tid] = 0.0f;
        s_obj_p10[tid] = 0.0f;
        s_obj_p50[tid] = 0.0f;
        s_obj_p90[tid] = 0.0f;

        const float* row = d_probs_or_logits + tid * kNumBins;
        if (cfg.input_is_logits) {
            float mx = row[0];
            #pragma unroll
            for (int k = 1; k < kNumBins; ++k) {
                mx = fmaxf(mx, row[k]);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < kNumBins; ++k) {
                const float e = __expf(row[k] - mx);
                s_probs[tid][k] = e;
                sum += e;
            }
            const float inv = 1.0f / fmaxf(sum, 1e-12f);
            #pragma unroll
            for (int k = 0; k < kNumBins; ++k) {
                s_probs[tid][k] *= inv;
            }
        } else {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < kNumBins; ++k) {
                const float v = fmaxf(row[k], 0.0f);
                s_probs[tid][k] = v;
                sum += v;
            }
            const float inv = 1.0f / fmaxf(sum, 1e-12f);
            #pragma unroll
            for (int k = 0; k < kNumBins; ++k) {
                s_probs[tid][k] *= inv;
            }
        }
    }
    __syncthreads();

    // Helper lambda to load a group's [19, 256] basis into shared memory (coalesced across 256 threads)
    int32_t cached_group = -1;
    int32_t cached_large = -1;
    auto ensure_basis = [&](int32_t grp, int32_t use_large) {
        if (grp == cached_group && use_large == cached_large) return;
        const float* src_table = use_large ? d_cdf_basis_435 : d_cdf_basis_250;
        const float* grp_base = src_table + static_cast<size_t>(grp) * kNumBins * kCdfGridSize;
        #pragma unroll
        for (int k = 0; k < kNumBins; ++k) {
            s_basis[k][tid] = grp_base[k * kCdfGridSize + tid];
        }
        cached_group = grp;
        cached_large = use_large;
        __syncthreads();
    };

    const bool check_contact = (water_fraction >= cfg.min_mask_frac_for_contact);

    // Step 1: Per-object analytical CDF -> [p10, p50, p90] -> C5 filtering
    for (int i = 0; i < N; ++i) {
        const BBox& b = s_boxes[i];
        int32_t g = b.group_id;
        if (g < 0 || g >= kNumGroups) g = 0;
        const float h_mean = table.group_height_mean_cm[g];
        const float h_sd = table.group_height_sd_cm[g];
        const int32_t obj_is_large = ((h_mean + 3.0f * h_sd) > kDefaultCdfMaxCm) ? 1 : 0;
        const double z_max_obj = obj_is_large ? static_cast<double>(kLargeCdfMaxCm)
                                              : static_cast<double>(kDefaultCdfMaxCm);

        ensure_basis(g, obj_is_large);

        // Compute cdf_i[tid] = sum_k probs[i, k] * basis[g, k, tid]
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < kNumBins; ++k) {
            acc = fmaf(s_probs[i][k], s_basis[k][tid], acc);
        }
        s_cdf[tid] = fminf(fmaxf(acc, 0.0f), 1.0f);
        __syncthreads();

        // Warp 0 inverts [p10, p50, p90] and applies C5 filter
        if (tid < 32) {
            const float p10 = warp_invert_quantile(s_cdf, z_max_obj, 0.10);
            const float p50 = warp_invert_quantile(s_cdf, z_max_obj, 0.50);
            const float p90 = warp_invert_quantile(s_cdf, z_max_obj, 0.90);
            if (tid == 0) {
                s_obj_p10[i] = p10;
                s_obj_p50[i] = p50;
                s_obj_p90[i] = p90;

                const float margin = cfg.truncation_margin_px;
                const bool truncated = (b.x1 <= margin) || (b.y1 <= margin) ||
                                       (b.x2 >= static_cast<float>(W) - margin) ||
                                       (b.y2 >= static_cast<float>(H) - margin);
                const float w80 = fmaxf(0.0f, p90 - p10);
                const bool too_wide = (w80 / fmaxf(h_mean, 1.0f)) > cfg.max_rel_width_80;
                const bool dry_base = check_contact && (b.water_contact >= 0.0f) &&
                                      (b.water_contact < cfg.water_contact_min);

                uint32_t fl = s_obj_flags[i];
                if (truncated) {
                    fl |= kBoxFlagDroppedTruncated;
                    s_obj_kept[i] = 0;
                } else if (too_wide) {
                    fl |= kBoxFlagDroppedWideInterval;
                    s_obj_kept[i] = 0;
                } else if (dry_base) {
                    fl |= kBoxFlagDroppedDryBase;
                    s_obj_kept[i] = 0;
                } else {
                    s_obj_kept[i] = 1;
                }
                s_obj_flags[i] = fl;
            }
        }
        __syncthreads();
    }

    // Step 2: Mark riders + compute normalized evidence weights (single thread, N <= 12)
    __shared__ int32_t s_n_kept;
    __shared__ int32_t s_mix_large;
    __shared__ int32_t s_has_wet_obj;
    if (tid == 0) {
        int32_t n_kept = 0;
        int32_t mix_large = 0;
        int32_t has_wet = 0;

        for (int i = 0; i < N; ++i) {
            if (!s_obj_kept[i]) continue;
            n_kept++;
            const int32_t g = (s_boxes[i].group_id >= 0 && s_boxes[i].group_id < kNumGroups)
                                  ? s_boxes[i].group_id
                                  : 0;
            if ((table.group_height_mean_cm[g] + 3.0f * table.group_height_sd_cm[g]) > kDefaultCdfMaxCm) {
                mix_large = 1;
            }
            if (s_boxes[i].water_contact >= cfg.water_override_contact_min) {
                has_wet = 1;
            }
            // Mark rider: person (group 0) overlapping a kept twowheel (group 3)
            if (g == 0) {
                const float p_area = box_area_dev(s_boxes[i]);
                if (p_area > 0.0f) {
                    for (int j = 0; j < N; ++j) {
                        if (!s_obj_kept[j] || s_boxes[j].group_id != 3) continue;
                        const float t_area = box_area_dev(s_boxes[j]);
                        if (t_area <= 0.0f) continue;
                        const float inter = inter_area_dev(s_boxes[i], s_boxes[j]);
                        if (inter / fminf(p_area, t_area) >= cfg.rider_overlap_ratio) {
                            const float tw_h = fmaxf(s_boxes[j].y2 - s_boxes[j].y1, 1.0f);
                            if (s_boxes[i].y2 <= s_boxes[j].y2 + 0.15f * tw_h) {
                                s_obj_flags[i] |= kBoxFlagIsRider;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Evidence weights
        const float Hf = fmaxf(static_cast<float>(H), 1.0f);
        double w_sum = 0.0;
        for (int i = 0; i < N; ++i) {
            if (!s_obj_kept[i]) {
                s_obj_w[i] = 0.0f;
                continue;
            }
            const BBox& b = s_boxes[i];
            const int32_t g = (b.group_id >= 0 && b.group_id < kNumGroups) ? b.group_id : 0;
            const double bh = fmax(static_cast<double>(b.y2 - b.y1), 1.0);
            const double conf = fmin(fmax(static_cast<double>(b.conf), 1e-3), 1.0);
            const double trust = static_cast<double>(table.group_trust[g]);
            double w = pow(conf, static_cast<double>(cfg.conf_power)) *
                       pow(fmin(bh / static_cast<double>(Hf), 1.0), static_cast<double>(cfg.size_power)) *
                       trust;
            if (cfg.sharpness_weight) {
                const double w80 = fmax(0.0, static_cast<double>(s_obj_p90[i] - s_obj_p10[i]));
                if (cfg.sharpness_ref_cm > 0.0f) {
                    const double r = w80 / fmax(static_cast<double>(cfg.sharpness_ref_cm), 1e-3);
                    w *= 1.0 / (1.0 + r * r);
                } else {
                    const double rel = w80 / fmax(static_cast<double>(table.group_height_mean_cm[g]), 1.0);
                    const double r = rel / fmax(static_cast<double>(cfg.sharpness_ref_rel), 1e-3);
                    w *= 1.0 / (1.0 + r * r);
                }
            }
            if (s_obj_flags[i] & kBoxFlagIsRider) {
                w *= static_cast<double>(cfg.rider_downweight);
            }
            w = fmax(w, 1e-9);
            s_obj_w[i] = static_cast<float>(w);
            w_sum += w;
        }
        if (w_sum > 1e-12) {
            for (int i = 0; i < N; ++i) {
                if (s_obj_kept[i]) {
                    s_obj_w[i] = static_cast<float>(static_cast<double>(s_obj_w[i]) / w_sum);
                }
            }
        }
        s_n_kept = n_kept;
        s_mix_large = mix_large;
        s_has_wet_obj = has_wet;
    }
    __syncthreads();

    // If all objects were filtered out by C5
    if (s_n_kept == 0) {
        if (tid == 0) {
            DepthEstimate out{};
            out.valid = 0;
            out.n_evidence = 0;
            out.n_dropped = N;
            out.level_id = 0;
            for (int i = 0; i < N; ++i) {
                out.obj_p10_cm[i] = s_obj_p10[i];
                out.obj_p50_cm[i] = s_obj_p50[i];
                out.obj_p90_cm[i] = s_obj_p90[i];
                out.obj_weights[i] = 0.0f;
                out.obj_kept[i] = 0;
                out.obj_flags[i] = s_obj_flags[i];
            }
            *d_out = out;
        }
        return;
    }

    // Step 3: Accumulate analytical mixture CDF cdf_mix[tid] across all 256 grid points
    float cdf_mix = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (!s_obj_kept[i]) continue;
        int32_t g = s_boxes[i].group_id;
        if (g < 0 || g >= kNumGroups) g = 0;
        ensure_basis(g, s_mix_large);
        float c_i = 0.0f;
        #pragma unroll
        for (int k = 0; k < kNumBins; ++k) {
            c_i = fmaf(s_probs[i][k], s_basis[k][tid], c_i);
        }
        cdf_mix = fmaf(s_obj_w[i], c_i, cdf_mix);
    }
    s_cdf[tid] = fminf(fmaxf(cdf_mix, 0.0f), 1.0f);
    __syncthreads();

    // Enforce monotonicity (inclusive max-scan over 256 elements in shared memory, 8 steps)
    for (int offset = 1; offset < kCdfGridSize; offset <<= 1) {
        const float val = (tid >= offset) ? fmaxf(s_cdf[tid], s_cdf[tid - offset]) : s_cdf[tid];
        __syncthreads();
        s_cdf[tid] = val;
        __syncthreads();
    }

    // Step 4: Warp 0 inverts mixture [p10, p50, p90] and writes final DepthEstimate
    if (tid < 32) {
        const double z_max_mix = s_mix_large ? static_cast<double>(kLargeCdfMaxCm)
                                             : static_cast<double>(kDefaultCdfMaxCm);
        const double lo_p = 0.5 * (1.0 - static_cast<double>(cfg.nominal_coverage));
        const double hi_p = 0.5 * (1.0 + static_cast<double>(cfg.nominal_coverage));
        const float lo = warp_invert_quantile(s_cdf, z_max_mix, lo_p);
        const float mid = warp_invert_quantile(s_cdf, z_max_mix, 0.50);
        const float hi = warp_invert_quantile(s_cdf, z_max_mix, hi_p);
        if (tid == 0) {
            s_mix_q[0] = fminf(lo, mid);
            s_mix_q[1] = mid;
            s_mix_q[2] = fmaxf(hi, mid);

            // Spread across kept object medians
            double mean_med = 0.0;
            for (int i = 0; i < N; ++i) {
                if (s_obj_kept[i]) mean_med += static_cast<double>(s_obj_w[i]) * static_cast<double>(s_obj_p50[i]);
            }
            double var_med = 0.0;
            for (int i = 0; i < N; ++i) {
                if (s_obj_kept[i]) {
                    const double diff = static_cast<double>(s_obj_p50[i]) - mean_med;
                    var_med += static_cast<double>(s_obj_w[i]) * diff * diff;
                }
            }

            DepthEstimate out{};
            out.p10_cm = s_mix_q[0];
            out.p50_cm = s_mix_q[1];
            out.p90_cm = s_mix_q[2];
            out.spread_cm = static_cast<float>(sqrt(fmax(var_med, 0.0)));
            out.level_id = level_of_cm_dev(out.p50_cm, table);
            out.n_evidence = s_n_kept;
            out.n_dropped = N - s_n_kept;
            out.valid = 1;
            out.water_object_override =
                (!is_flooded_in && water_fraction >= cfg.water_override_threshold && s_has_wet_obj) ? 1 : 0;
            out.scene_object_conflict = (!is_flooded_in && out.p50_cm >= cfg.conflict_cm) ? 1 : 0;

            for (int i = 0; i < N; ++i) {
                out.obj_p10_cm[i] = s_obj_p10[i];
                out.obj_p50_cm[i] = s_obj_p50[i];
                out.obj_p90_cm[i] = s_obj_p90[i];
                out.obj_weights[i] = s_obj_w[i];
                out.obj_kept[i] = s_obj_kept[i];
                out.obj_flags[i] = s_obj_flags[i];
            }
            *d_out = out;
        }
    }
}

}  // namespace

void launch_depth_fusion(
    const float* d_probs_or_logits,
    const BBox* d_boxes,
    const int32_t* d_num_boxes,
    const FrameParams* d_params,
    const WaterPostOut* d_water_post,
    const float* d_cdf_basis_250,
    const float* d_cdf_basis_435,
    DepthEstimate* d_out,
    const DepthFusionConfig& cfg,
    const ObjectTableConst& table,
    cudaStream_t stream
) {
    depth_fusion_kernel<<<1, kCdfGridSize, 0, stream>>>(
        d_probs_or_logits, d_boxes, d_num_boxes, 0, d_params, 0, 0, d_water_post, -1.0f, 1,
        d_cdf_basis_250, d_cdf_basis_435, d_out, cfg, table
    );
}

void launch_depth_fusion_standalone(
    const float* d_probs_or_logits,
    const BBox* d_boxes,
    int32_t num_boxes,
    int32_t frame_w,
    int32_t frame_h,
    float water_fraction,
    int32_t is_flooded_in,
    const float* d_cdf_basis_250,
    const float* d_cdf_basis_435,
    DepthEstimate* d_out,
    const DepthFusionConfig& cfg,
    const ObjectTableConst& table,
    cudaStream_t stream
) {
    depth_fusion_kernel<<<1, kCdfGridSize, 0, stream>>>(
        d_probs_or_logits, d_boxes, nullptr, num_boxes, nullptr, frame_w, frame_h, nullptr,
        water_fraction, is_flooded_in, d_cdf_basis_250, d_cdf_basis_435, d_out, cfg, table
    );
}

}  // namespace floodwatch::kernels
