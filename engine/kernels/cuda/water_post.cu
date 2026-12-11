#include "floodwatch/kernels.hpp"

#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

__device__ __forceinline__ float sigmoid_clamped_f(float x) {
    const float c = fminf(fmaxf(x, -60.0f), 60.0f);
    return 1.0f / (1.0f + __expf(-c));
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void water_post_zero_kernel(uint32_t* __restrict__ d_wet_count) {
    if (threadIdx.x == 0) *d_wet_count = 0u;
}

// Vectorized float4 load + sigmoid + uchar4 mask store + warp-shuffle reduction
__global__ void water_post_mask_reduce_kernel(
    const float* __restrict__ d_water_logits,
    int32_t total_pixels,
    uint8_t* __restrict__ d_water_mask,
    uint32_t* __restrict__ d_wet_count
) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const int n_vec4 = total_pixels >> 2;

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(d_water_logits);
    uchar4* __restrict__ out4 = reinterpret_cast<uchar4*>(d_water_mask);

    uint32_t local_wet = 0u;
    for (int i = idx; i < n_vec4; i += stride) {
        const float4 v = in4[i];
        const uint8_t m0 = (sigmoid_clamped_f(v.x) >= 0.5f) ? 1u : 0u;
        const uint8_t m1 = (sigmoid_clamped_f(v.y) >= 0.5f) ? 1u : 0u;
        const uint8_t m2 = (sigmoid_clamped_f(v.z) >= 0.5f) ? 1u : 0u;
        const uint8_t m3 = (sigmoid_clamped_f(v.w) >= 0.5f) ? 1u : 0u;
        out4[i] = make_uchar4(m0, m1, m2, m3);
        local_wet += static_cast<uint32_t>(m0 + m1 + m2 + m3);
    }

    // Handle tail if total_pixels is not divisible by 4
    const int tail_start = n_vec4 << 2;
    for (int i = tail_start + idx; i < total_pixels; i += stride) {
        const uint8_t m = (sigmoid_clamped_f(d_water_logits[i]) >= 0.5f) ? 1u : 0u;
        d_water_mask[i] = m;
        local_wet += static_cast<uint32_t>(m);
    }

    // Warp-level reduction
    local_wet = warp_reduce_sum_u32(local_wet);

    __shared__ uint32_t s_warp[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp_id] = local_wet;
    __syncthreads();

    if (tid == 0) {
        uint32_t block_sum = 0u;
        const int n_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) block_sum += s_warp[w];
        if (block_sum > 0u) atomicAdd(d_wet_count, block_sum);
    }
}

__global__ void water_post_rule_kernel(
    const float* __restrict__ d_pres_logit,
    const uint32_t* __restrict__ d_wet_count,
    int32_t total_pixels,
    WaterPostOut* __restrict__ d_out,
    FloodRuleConfig rule
) {
    if (threadIdx.x != 0) return;
    const uint32_t wet_cnt = *d_wet_count;
    const double wf = (total_pixels > 0)
                          ? (static_cast<double>(wet_cnt) / static_cast<double>(total_pixels))
                          : 0.0;
    const double pres_raw = static_cast<double>(d_pres_logit[0]);
    const double pres_clamped_logit = fmin(fmax(pres_raw, -60.0), 60.0);
    const double presence = 1.0 / (1.0 + exp(-pres_clamped_logit));

    // Exact match to src/floodwatch/runtime/flood_rule.py::decide (logistic v2)
    constexpr double kEps = 1e-4;
    const double p_clip = fmin(fmax(presence, kEps), 1.0 - kEps);
    const double logit_p = log(p_clip / (1.0 - p_clip));
    const double z = static_cast<double>(rule.coef_logit_presence) * logit_p +
                     static_cast<double>(rule.coef_water_fraction) * wf +
                     static_cast<double>(rule.bias);
    double score = 1.0 / (1.0 + exp(-z));
    bool flooded = (score >= static_cast<double>(rule.threshold));
    int32_t conflict = 0;

    if (flooded && wf < static_cast<double>(rule.min_water_confirm)) {
        flooded = false;
        score = fmin(score, 0.49);
        conflict = 1;
    }

    const bool can_water_override = (wf >= static_cast<double>(rule.water_override_threshold));
    const bool early_exit =
        (rule.early_exit_enabled != 0) &&
        (!flooded) &&
        (wf < static_cast<double>(rule.early_exit_max_wf)) &&
        (presence < static_cast<double>(rule.early_exit_max_presence)) &&
        (!can_water_override);

    WaterPostOut out{};
    out.presence = static_cast<float>(presence);
    out.water_fraction = static_cast<float>(wf);
    out.flood_score = static_cast<float>(score);
    out.is_flooded = flooded ? 1 : 0;
    out.conflict = conflict;
    out.early_exit_flag = early_exit ? 1 : 0;
    out.wet_pixel_count = static_cast<int32_t>(wet_cnt);
    *d_out = out;
}

}  // namespace

void launch_water_post(
    const float* d_water_logits,
    const float* d_pres_logit,
    int32_t mask_h,
    int32_t mask_w,
    uint8_t* d_water_mask,
    uint32_t* d_wet_count,
    WaterPostOut* d_out,
    const FloodRuleConfig& rule,
    cudaStream_t stream
) {
    const int32_t total = mask_h * mask_w;
    water_post_zero_kernel<<<1, 1, 0, stream>>>(d_wet_count);
    // 147,456 / 4 = 36,864 float4 items -> 128 blocks x 256 threads = 32,768 threads (~1-2 iters/thread)
    const int blocks = 128;
    const int threads = 256;
    water_post_mask_reduce_kernel<<<blocks, threads, 0, stream>>>(
        d_water_logits, total, d_water_mask, d_wet_count
    );
    water_post_rule_kernel<<<1, 1, 0, stream>>>(
        d_pres_logit, d_wet_count, total, d_out, rule
    );
}

}  // namespace floodwatch::kernels
