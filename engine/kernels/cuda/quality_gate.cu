#include "floodwatch/kernels.hpp"

#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

// Exact OpenCV CV_BGR2GRAY / CV_RGB2GRAY 8-bit 15-bit fixed-point luminance (0 bit mismatches):
//   (9798 * R + 19235 * G + 3735 * B + 16384) >> 15
__device__ __forceinline__ uint8_t rgb_to_gray_cv(uint8_t r, uint8_t g, uint8_t b) {
    return static_cast<uint8_t>((9798u * r + 19235u * g + 3735u * b + 16384u) >> 15);
}

// OpenCV BORDER_REFLECT_101 coordinate clamp
__device__ __forceinline__ int32_t reflect101(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    if (i < 0) {
        i = -i;
        if (i >= n) i = n - 1;
    } else if (i >= n) {
        i = 2 * n - 2 - i;
        if (i < 0) i = 0;
    }
    return i;
}

__device__ __forceinline__ uint8_t sample_gray_dev(
    const uint8_t* __restrict__ frame,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr
) {
    const int32_t rx = reflect101(x, w);
    const int32_t ry = reflect101(y, h);
    const uint8_t* p = frame + static_cast<size_t>(ry) * pitch + static_cast<size_t>(rx) * channels;
    if (channels == 1) return p[0];
    if (channels == 4) {
        const uchar4 v = *reinterpret_cast<const uchar4*>(p);
        return is_bgr ? rgb_to_gray_cv(v.z, v.y, v.x) : rgb_to_gray_cv(v.x, v.y, v.z);
    }
    const uint8_t c0 = p[0];
    const uint8_t c1 = p[1];
    const uint8_t c2 = p[2];
    return is_bgr ? rgb_to_gray_cv(c2, c1, c0) : rgb_to_gray_cv(c0, c1, c2);
}

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// Tile dimensions: 32x8 threads = 256 threads (8 warps) per CTA.
// Shared memory tile has 1-px halo on all 4 sides => 34x10 bytes.
constexpr int kTileW = 32;
constexpr int kTileH = 8;

__global__ void quality_gate_zero_kernel(double* __restrict__ d_acc) {
    if (threadIdx.x < 8) d_acc[threadIdx.x] = 0.0;
}

__global__ void quality_gate_tile_kernel(
    const uint8_t* __restrict__ d_frame,
    const FrameParams* __restrict__ d_params,
    double* __restrict__ d_acc,
    float edge_grad_threshold
) {
    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;
    if (W <= 0 || H <= 0) return;

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int tid = ty * kTileW + tx;

    // 10 rows x 36 cols (padded for bank-conflict-free access)
    __shared__ uint8_t s_gray[kTileH + 2][kTileW + 4];
    // Staging row buffer for 128-bit (uchar4) coalesced loads on 3-channel interior tiles
    __shared__ uint8_t s_rgb_row[kTileH + 2][128];

    // Accumulate in exact native integers (avoids 1/64-rate FP64 pipe on consumer Ampere/RTX 3050!)
    uint32_t loc_sum_g = 0u;
    uint64_t loc_sum_g2 = 0ull;
    int64_t loc_sum_lap = 0ll;
    uint64_t loc_sum_lap2 = 0ull;
    uint32_t loc_dark = 0u;
    uint32_t loc_edge = 0u;

    const int tiles_x = (W + kTileW - 1) / kTileW;
    const int tiles_y = (H + kTileH - 1) / kTileH;

    // Persistent grid-stride loop over (tiles_y x tiles_x) so gridDim is constant for CUDA Graphs!
    for (int tile_y = blockIdx.y; tile_y < tiles_y; tile_y += gridDim.y) {
        const int y0 = tile_y * kTileH;
        for (int tile_x = blockIdx.x; tile_x < tiles_x; tile_x += gridDim.x) {
            const int x0 = tile_x * kTileW;

            // Check if the full 34x10 halo tile is strictly interior with 4-byte tail headroom
            const bool interior_rgb3 = (channels == 3) && (x0 >= 1) && (x0 + kTileW + 2 <= W) &&
                                       (y0 >= 1) && (y0 + kTileH + 1 <= H);

            if (interior_rgb3) {
                // Cooperative coalesced 32-bit (uchar4) loads: each of 10 rows needs 34*3 = 102 bytes.
                // Align down to 4-byte boundary -> at most 27 uint32 loads (108 bytes) per row.
                for (int r = ty; r < kTileH + 2; r += kTileH) {
                    const int gy = y0 + r - 1;
                    const size_t byte_off = static_cast<size_t>(gy) * pitch + static_cast<size_t>(x0 - 1) * 3;
                    const size_t aligned_off = byte_off & ~static_cast<size_t>(3);
                    const int shift = static_cast<int>(byte_off - aligned_off);
                    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_frame + aligned_off);
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_rgb_row[r]);
                    if (tx < 27) {
                        dst_u32[tx] = src_u32[tx];
                    }
                    __syncwarp();
                    const uint8_t* rgb_base = s_rgb_row[r] + shift;
                    // Convert 34 pixels across 32 lanes (lanes 0,1 convert extra halo pixels 32,33)
                    {
                        const uint8_t c0 = rgb_base[tx * 3 + 0];
                        const uint8_t c1 = rgb_base[tx * 3 + 1];
                        const uint8_t c2 = rgb_base[tx * 3 + 2];
                        s_gray[r][tx] = is_bgr ? rgb_to_gray_cv(c2, c1, c0) : rgb_to_gray_cv(c0, c1, c2);
                    }
                    if (tx < 2) {
                        const int col = 32 + tx;
                        const uint8_t c0 = rgb_base[col * 3 + 0];
                        const uint8_t c1 = rgb_base[col * 3 + 1];
                        const uint8_t c2 = rgb_base[col * 3 + 2];
                        s_gray[r][col] = is_bgr ? rgb_to_gray_cv(c2, c1, c0) : rgb_to_gray_cv(c0, c1, c2);
                    }
                }
            } else {
                // Boundary / general-channel path with BORDER_REFLECT_101
                for (int r = ty; r < kTileH + 2; r += kTileH) {
                    const int gy = y0 + r - 1;
                    s_gray[r][tx] = sample_gray_dev(d_frame, x0 + tx - 1, gy, W, H, pitch, channels, is_bgr);
                    if (tx < 2) {
                        const int col = 32 + tx;
                        s_gray[r][col] = sample_gray_dev(d_frame, x0 + col - 1, gy, W, H, pitch, channels, is_bgr);
                    }
                }
            }
            __syncthreads();

            const int px = x0 + tx;
            const int py = y0 + ty;
            if (px < W && py < H) {
                const int g_c = static_cast<int>(s_gray[ty + 1][tx + 1]);
                const int g_u = static_cast<int>(s_gray[ty][tx + 1]);
                const int g_d = static_cast<int>(s_gray[ty + 2][tx + 1]);
                const int g_l = static_cast<int>(s_gray[ty + 1][tx]);
                const int g_r = static_cast<int>(s_gray[ty + 1][tx + 2]);

                loc_sum_g += static_cast<uint32_t>(g_c);
                loc_sum_g2 += static_cast<uint64_t>(g_c * g_c);
                if (g_c < 25) loc_dark += 1u;

                // Exact OpenCV 3x3 ksize=1 Laplacian: u + d + l + r - 4*c
                const int lap = g_u + g_d + g_l + g_r - 4 * g_c;
                loc_sum_lap += static_cast<int64_t>(lap);
                loc_sum_lap2 += static_cast<uint64_t>(lap * lap);

                // Sobel L1 gradient magnitude |Gx| + |Gy| for texture/edge density
                const int g_ul = static_cast<int>(s_gray[ty][tx]);
                const int g_ur = static_cast<int>(s_gray[ty][tx + 2]);
                const int g_dl = static_cast<int>(s_gray[ty + 2][tx]);
                const int g_dr = static_cast<int>(s_gray[ty + 2][tx + 2]);
                const int gx = -g_ul + g_ur - 2 * g_l + 2 * g_r - g_dl + g_dr;
                const int gy_s = -g_ul - 2 * g_u - g_ur + g_dl + 2 * g_d + g_dr;
                const int mag = abs(gx) + abs(gy_s);
                if (static_cast<float>(mag) >= edge_grad_threshold) {
                    loc_edge += 1u;
                }
            }
            __syncthreads();
        }
    }

    // Convert once per thread to double for warp-shuffle reduction
    double d_sum_g = warp_reduce_sum_d(static_cast<double>(loc_sum_g));
    double d_sum_g2 = warp_reduce_sum_d(static_cast<double>(loc_sum_g2));
    double d_sum_lap = warp_reduce_sum_d(static_cast<double>(loc_sum_lap));
    double d_sum_lap2 = warp_reduce_sum_d(static_cast<double>(loc_sum_lap2));
    double d_dark = warp_reduce_sum_d(static_cast<double>(loc_dark));
    double d_edge = warp_reduce_sum_d(static_cast<double>(loc_edge));

    __shared__ double s_warp[6][8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_warp[0][warp_id] = d_sum_g;
        s_warp[1][warp_id] = d_sum_g2;
        s_warp[2][warp_id] = d_sum_lap;
        s_warp[3][warp_id] = d_sum_lap2;
        s_warp[4][warp_id] = d_dark;
        s_warp[5][warp_id] = d_edge;
    }
    __syncthreads();

    // Warp 0 reduces the 8 warp sums and executes 6 global atomicAdds per CTA
    if (tid < 6) {
        double block_sum = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            block_sum += s_warp[tid][w];
        }
        if (block_sum != 0.0) {
            atomicAdd(&d_acc[tid], block_sum);
        }
    }
}

__global__ void quality_gate_finalize_kernel(
    const double* __restrict__ d_acc,
    const FrameParams* __restrict__ d_params,
    QualityStats* __restrict__ d_out,
    QualityConfig cfg
) {
    if (threadIdx.x != 0) return;
    const double n = static_cast<double>(d_params->width) * static_cast<double>(d_params->height);
    QualityStats st{};
    if (n <= 0.0) {
        st.flags = kQFlagDecodeFailed;
        st.hard_reject = 1;
        *d_out = st;
        return;
    }
    const double mean_g = d_acc[0] / n;
    const double var_g = fmax(0.0, d_acc[1] / n - mean_g * mean_g);
    const double std_g = sqrt(var_g);

    const double mean_lap = d_acc[2] / n;
    const double var_lap = fmax(0.0, d_acc[3] / n - mean_lap * mean_lap);

    const double dark_frac = d_acc[4] / n;
    const double edge_dens = d_acc[5] / n;

    uint32_t flags = kQFlagNone;
    if (var_lap < static_cast<double>(cfg.blur_threshold)) flags |= kQFlagBlur;
    if (mean_g < static_cast<double>(cfg.dark_threshold)) flags |= kQFlagDark;
    if (mean_g > static_cast<double>(cfg.bright_threshold)) flags |= kQFlagOverexposed;
    if (std_g < static_cast<double>(cfg.contrast_threshold)) flags |= kQFlagLowContrast;
    if (edge_dens < static_cast<double>(cfg.no_texture_threshold)) flags |= kQFlagNoTexture;

    const bool possible_occlusion =
        (std_g < static_cast<double>(cfg.occlusion_std_max)) &&
        (edge_dens < static_cast<double>(cfg.occlusion_edge_max)) &&
        (mean_g >= static_cast<double>(cfg.occlusion_mean_min)) &&
        (mean_g < static_cast<double>(cfg.occlusion_mean_max));
    if (possible_occlusion) flags |= kQFlagPossibleOcclusion;

    st.brightness_mean = static_cast<float>(mean_g);
    st.brightness_var = static_cast<float>(var_g);
    st.contrast_std = static_cast<float>(std_g);
    st.laplacian_var = static_cast<float>(var_lap);
    st.dark_fraction = static_cast<float>(dark_frac);
    st.edge_density = static_cast<float>(edge_dens);
    st.flags = flags;
    st.hard_reject = possible_occlusion ? 1 : 0;
    st.is_night = (mean_g < static_cast<double>(cfg.dark_threshold)) ? 1 : 0;
    *d_out = st;
}

}  // namespace

void launch_quality_gate(
    const uint8_t* d_frame,
    const FrameParams* d_params,
    double* d_acc,
    QualityStats* d_out,
    const QualityConfig& cfg,
    cudaStream_t stream
) {
    quality_gate_zero_kernel<<<1, 8, 0, stream>>>(d_acc);
    // Fixed persistent grid (16x16 = 256 CTAs -> full occupancy on RTX 3050's 16 SMs, graph-safe!)
    const dim3 grid(16, 16);
    const dim3 block(kTileW, kTileH);
    quality_gate_tile_kernel<<<grid, block, 0, stream>>>(d_frame, d_params, d_acc, cfg.edge_grad_threshold);
    quality_gate_finalize_kernel<<<1, 1, 0, stream>>>(d_acc, d_params, d_out, cfg);
}

}  // namespace floodwatch::kernels
