#include "floodwatch/kernels.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

// ImageNet normalization constants: (x / 255 - mean) / std = x * alpha + beta
inline constexpr float kInv255 = 1.0f / 255.0f;
inline constexpr float kMeanR = 0.485f, kMeanG = 0.456f, kMeanB = 0.406f;
inline constexpr float kInvStdR = 1.0f / 0.229f, kInvStdG = 1.0f / 0.224f, kInvStdB = 1.0f / 0.225f;

__device__ __forceinline__ void load_rgb_clamped(
    const uint8_t* __restrict__ frame,
    int32_t x,
    int32_t y,
    int32_t W,
    int32_t H,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr,
    float& r,
    float& g,
    float& b
) {
    x = max(0, min(W - 1, x));
    y = max(0, min(H - 1, y));
    const uint8_t* p = frame + static_cast<size_t>(y) * pitch + static_cast<size_t>(x) * channels;
    if (channels == 4) {
        const uchar4 v = *reinterpret_cast<const uchar4*>(p);
        if (is_bgr) {
            r = static_cast<float>(v.z);
            g = static_cast<float>(v.y);
            b = static_cast<float>(v.x);
        } else {
            r = static_cast<float>(v.x);
            g = static_cast<float>(v.y);
            b = static_cast<float>(v.z);
        }
    } else if (channels == 1) {
        r = g = b = static_cast<float>(p[0]);
    } else {
        const float c0 = static_cast<float>(p[0]);
        const float c1 = static_cast<float>(p[1]);
        const float c2 = static_cast<float>(p[2]);
        if (is_bgr) {
            r = c2;
            g = c1;
            b = c0;
        } else {
            r = c0;
            g = c1;
            b = c2;
        }
    }
}

// Center-aligned bilinear interpolation matching OpenCV INTER_LINEAR and PIL BILINEAR (for upsampling/mild downsampling)
__device__ __forceinline__ void sample_bilinear_rgb(
    const uint8_t* __restrict__ frame,
    float sx,
    float sy,
    int32_t W,
    int32_t H,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr,
    float& out_r,
    float& out_g,
    float& out_b
) {
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(W - 1));
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(H - 1));
    const int32_t x0 = static_cast<int32_t>(floorf(sx));
    const int32_t y0 = static_cast<int32_t>(floorf(sy));
    const int32_t x1 = min(x0 + 1, W - 1);
    const int32_t y1 = min(y0 + 1, H - 1);
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    float r00, g00, b00, r10, g10, b10, r01, g01, b01, r11, g11, b11;
    load_rgb_clamped(frame, x0, y0, W, H, pitch, channels, is_bgr, r00, g00, b00);
    load_rgb_clamped(frame, x1, y0, W, H, pitch, channels, is_bgr, r10, g10, b10);
    load_rgb_clamped(frame, x0, y1, W, H, pitch, channels, is_bgr, r01, g01, b01);
    load_rgb_clamped(frame, x1, y1, W, H, pitch, channels, is_bgr, r11, g11, b11);

    out_r = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11;
    out_g = w00 * g00 + w10 * g10 + w01 * g01 + w11 * g11;
    out_b = w00 * b00 + w10 * b10 + w01 * b01 + w11 * b11;
}

// Exact 1-pass PIL Image.Resampling.BILINEAR (anti-aliased tent filter when downsampling,
// exact horizontal+vertical uint8 rounding matching Pillow Resample.c bit-for-bit!)
__device__ __forceinline__ void sample_pil_bilinear_rgb(
    const uint8_t* __restrict__ frame,
    int32_t ox,
    int32_t oy,
    int32_t W,
    int32_t H,
    int32_t dst_w,
    int32_t dst_h,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr,
    float& out_r,
    float& out_g,
    float& out_b
) {
    const float sx = static_cast<float>(W) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(H) / static_cast<float>(dst_h);
    const float sup_x = fmaxf(1.0f, sx);
    const float sup_y = fmaxf(1.0f, sy);
    const float inv_sup_x = 1.0f / sup_x;
    const float inv_sup_y = 1.0f / sup_y;

    const float cx = (static_cast<float>(ox) + 0.5f) * sx;
    const float cy = (static_cast<float>(oy) + 0.5f) * sy;

    const int32_t x0 = max(0, static_cast<int32_t>(floorf(cx - sup_x + 0.5f)));
    const int32_t x1 = min(W, static_cast<int32_t>(floorf(cx + sup_x + 0.5f)));
    const int32_t y0 = max(0, static_cast<int32_t>(floorf(cy - sup_y + 0.5f)));
    const int32_t y1 = min(H, static_cast<int32_t>(floorf(cy + sup_y + 0.5f)));

    // Compute normalization sum for x weights once
    float wx_sum = 0.0f;
    for (int32_t ix = x0; ix < x1; ++ix) {
        wx_sum += fmaxf(0.0f, 1.0f - fabsf((static_cast<float>(ix) + 0.5f - cx) * inv_sup_x));
    }
    const float inv_wx = (wx_sum > 1e-6f) ? (1.0f / wx_sum) : 1.0f;

    float vr = 0.0f, vg = 0.0f, vb = 0.0f, wy_sum = 0.0f;
    for (int32_t iy = y0; iy < y1; ++iy) {
        const float wy = fmaxf(0.0f, 1.0f - fabsf((static_cast<float>(iy) + 0.5f - cy) * inv_sup_y));
        if (wy <= 0.0f) continue;
        float hr = 0.0f, hg = 0.0f, hb = 0.0f;
        for (int32_t ix = x0; ix < x1; ++ix) {
            const float wx = fmaxf(0.0f, 1.0f - fabsf((static_cast<float>(ix) + 0.5f - cx) * inv_sup_x)) * inv_wx;
            float r, g, b;
            load_rgb_clamped(frame, ix, iy, W, H, pitch, channels, is_bgr, r, g, b);
            hr = fmaf(wx, r, hr);
            hg = fmaf(wx, g, hg);
            hb = fmaf(wx, b, hb);
        }
        // Horizontal uint8 rounding matching Pillow's horizontal pass
        hr = fminf(fmaxf(floorf(hr + 0.5f), 0.0f), 255.0f);
        hg = fminf(fmaxf(floorf(hg + 0.5f), 0.0f), 255.0f);
        hb = fminf(fmaxf(floorf(hb + 0.5f), 0.0f), 255.0f);

        vr = fmaf(wy, hr, vr);
        vg = fmaf(wy, hg, vg);
        vb = fmaf(wy, hb, vb);
        wy_sum += wy;
    }
    const float inv_wy = (wy_sum > 1e-6f) ? (1.0f / wy_sum) : 1.0f;
    out_r = fminf(fmaxf(floorf(vr * inv_wy + 0.5f), 0.0f), 255.0f);
    out_g = fminf(fmaxf(floorf(vg * inv_wy + 0.5f), 0.0f), 255.0f);
    out_b = fminf(fmaxf(floorf(vb * inv_wy + 0.5f), 0.0f), 255.0f);
}

// FP32: 4 pixels per thread -> 128-bit float4 coalesced writes to NCHW [1, 3, 384, 384]
__global__ void preprocess_wp_fp32_kernel(
    const uint8_t* __restrict__ d_frame,
    const FrameParams* __restrict__ d_params,
    float* __restrict__ d_out
) {
    const int qx = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. 95 (96 * 4 = 384)
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;  // 0 .. 383
    if (qx >= (kWpWidth / 4) || oy >= kWpHeight) return;

    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;

    float4 rv, gv, bv;
    float* r_arr = reinterpret_cast<float*>(&rv);
    float* g_arr = reinterpret_cast<float*>(&gv);
    float* b_arr = reinterpret_cast<float*>(&bv);

    const int base_x = qx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float r, g, b;
        sample_pil_bilinear_rgb(d_frame, base_x + i, oy, W, H, kWpWidth, kWpHeight, pitch, channels, is_bgr, r, g, b);
        r_arr[i] = (r * kInv255 - kMeanR) * kInvStdR;
        g_arr[i] = (g * kInv255 - kMeanG) * kInvStdG;
        b_arr[i] = (b * kInv255 - kMeanB) * kInvStdB;
    }

    const int plane_q = (kWpHeight * kWpWidth) / 4;
    const int q_idx = oy * (kWpWidth / 4) + qx;
    float4* out4 = reinterpret_cast<float4*>(d_out);
    out4[0 * plane_q + q_idx] = rv;
    out4[1 * plane_q + q_idx] = gv;
    out4[2 * plane_q + q_idx] = bv;
}

// FP16: 2 pixels per thread -> coalesced half2 writes to NCHW [1, 3, 384, 384]
__global__ void preprocess_wp_fp16_kernel(
    const uint8_t* __restrict__ d_frame,
    const FrameParams* __restrict__ d_params,
    __half* __restrict__ d_out
) {
    const int px2 = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. 191 (192 * 2 = 384)
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;   // 0 .. 383
    if (px2 >= (kWpWidth / 2) || oy >= kWpHeight) return;

    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;

    float r0, g0, b0, r1, g1, b1;
    const int x0 = px2 * 2;
    sample_pil_bilinear_rgb(d_frame, x0, oy, W, H, kWpWidth, kWpHeight, pitch, channels, is_bgr, r0, g0, b0);
    sample_pil_bilinear_rgb(d_frame, x0 + 1, oy, W, H, kWpWidth, kWpHeight, pitch, channels, is_bgr, r1, g1, b1);

    const __half2 rh = __floats2half2_rn((r0 * kInv255 - kMeanR) * kInvStdR, (r1 * kInv255 - kMeanR) * kInvStdR);
    const __half2 gh = __floats2half2_rn((g0 * kInv255 - kMeanG) * kInvStdG, (g1 * kInv255 - kMeanG) * kInvStdG);
    const __half2 bh = __floats2half2_rn((b0 * kInv255 - kMeanB) * kInvStdB, (b1 * kInv255 - kMeanB) * kInvStdB);

    const int plane_h2 = (kWpHeight * kWpWidth) / 2;
    const int idx2 = oy * (kWpWidth / 2) + px2;
    __half2* out2 = reinterpret_cast<__half2*>(d_out);
    out2[0 * plane_h2 + idx2] = rh;
    out2[1 * plane_h2 + idx2] = gh;
    out2[2 * plane_h2 + idx2] = bh;
}

// FP32: Letterbox 512x512 with 114/255 pad -> 128-bit float4 coalesced NCHW writes
__global__ void preprocess_det_fp32_kernel(
    const uint8_t* __restrict__ d_frame,
    const FrameParams* __restrict__ d_params,
    float* __restrict__ d_out
) {
    const int qx = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. 127 (128 * 4 = 512)
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;  // 0 .. 511
    if (qx >= (kDetWidth / 4) || oy >= kDetHeight) return;

    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;
    const int32_t pad_l = d_params->det_pad_left;
    const int32_t pad_t = d_params->det_pad_top;
    const int32_t nw = max(d_params->det_nw, 1);
    const int32_t nh = max(d_params->det_nh, 1);

    constexpr float kPadVal = 114.0f / 255.0f;
    const float inv_sx = static_cast<float>(W) / static_cast<float>(nw);
    const float inv_sy = static_cast<float>(H) / static_cast<float>(nh);

    const int iy = oy - pad_t;
    const bool y_in = (iy >= 0 && iy < nh);
    const float sy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;

    float4 rv, gv, bv;
    float* r_arr = reinterpret_cast<float*>(&rv);
    float* g_arr = reinterpret_cast<float*>(&gv);
    float* b_arr = reinterpret_cast<float*>(&bv);

    const int base_x = qx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ix = (base_x + i) - pad_l;
        if (y_in && ix >= 0 && ix < nw) {
            const float sx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            float r, g, b;
            sample_bilinear_rgb(d_frame, sx, sy, W, H, pitch, channels, is_bgr, r, g, b);
            r_arr[i] = r * kInv255;
            g_arr[i] = g * kInv255;
            b_arr[i] = b * kInv255;
        } else {
            r_arr[i] = kPadVal;
            g_arr[i] = kPadVal;
            b_arr[i] = kPadVal;
        }
    }

    const int plane_q = (kDetHeight * kDetWidth) / 4;
    const int q_idx = oy * (kDetWidth / 4) + qx;
    float4* out4 = reinterpret_cast<float4*>(d_out);
    out4[0 * plane_q + q_idx] = rv;
    out4[1 * plane_q + q_idx] = gv;
    out4[2 * plane_q + q_idx] = bv;
}

// FP16: Letterbox 512x512 -> coalesced half2 NCHW writes
__global__ void preprocess_det_fp16_kernel(
    const uint8_t* __restrict__ d_frame,
    const FrameParams* __restrict__ d_params,
    __half* __restrict__ d_out
) {
    const int px2 = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. 255 (256 * 2 = 512)
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;   // 0 .. 511
    if (px2 >= (kDetWidth / 2) || oy >= kDetHeight) return;

    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;
    const int32_t pad_l = d_params->det_pad_left;
    const int32_t pad_t = d_params->det_pad_top;
    const int32_t nw = max(d_params->det_nw, 1);
    const int32_t nh = max(d_params->det_nh, 1);

    constexpr float kPadVal = 114.0f / 255.0f;
    const float inv_sx = static_cast<float>(W) / static_cast<float>(nw);
    const float inv_sy = static_cast<float>(H) / static_cast<float>(nh);

    const int iy = oy - pad_t;
    const bool y_in = (iy >= 0 && iy < nh);
    const float sy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;

    float r[2], g[2], b[2];
    const int base_x = px2 * 2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ix = (base_x + i) - pad_l;
        if (y_in && ix >= 0 && ix < nw) {
            const float sx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            float cr, cg, cb;
            sample_bilinear_rgb(d_frame, sx, sy, W, H, pitch, channels, is_bgr, cr, cg, cb);
            r[i] = cr * kInv255;
            g[i] = cg * kInv255;
            b[i] = cb * kInv255;
        } else {
            r[i] = g[i] = b[i] = kPadVal;
        }
    }

    const int plane_h2 = (kDetHeight * kDetWidth) / 2;
    const int idx2 = oy * (kDetWidth / 2) + px2;
    __half2* out2 = reinterpret_cast<__half2*>(d_out);
    out2[0 * plane_h2 + idx2] = __floats2half2_rn(r[0], r[1]);
    out2[1 * plane_h2 + idx2] = __floats2half2_rn(g[0], g[1]);
    out2[2 * plane_h2 + idx2] = __floats2half2_rn(b[0], b[1]);
}

}  // namespace

void launch_preprocess_wp(
    const uint8_t* d_frame,
    const FrameParams* d_params,
    float* d_out_fp32,
    __half* d_out_fp16,
    bool out_fp16,
    cudaStream_t stream
) {
    if (out_fp16) {
        const dim3 block(32, 8);
        const dim3 grid(((kWpWidth / 2) + block.x - 1) / block.x, (kWpHeight + block.y - 1) / block.y);
        preprocess_wp_fp16_kernel<<<grid, block, 0, stream>>>(d_frame, d_params, d_out_fp16);
    } else {
        const dim3 block(32, 8);
        const dim3 grid(((kWpWidth / 4) + block.x - 1) / block.x, (kWpHeight + block.y - 1) / block.y);
        preprocess_wp_fp32_kernel<<<grid, block, 0, stream>>>(d_frame, d_params, d_out_fp32);
    }
}

void launch_preprocess_det(
    const uint8_t* d_frame,
    const FrameParams* d_params,
    float* d_out_fp32,
    __half* d_out_fp16,
    bool out_fp16,
    cudaStream_t stream
) {
    if (out_fp16) {
        const dim3 block(32, 8);
        const dim3 grid(((kDetWidth / 2) + block.x - 1) / block.x, (kDetHeight + block.y - 1) / block.y);
        preprocess_det_fp16_kernel<<<grid, block, 0, stream>>>(d_frame, d_params, d_out_fp16);
    } else {
        const dim3 block(32, 8);
        const dim3 grid(((kDetWidth / 4) + block.x - 1) / block.x, (kDetHeight + block.y - 1) / block.y);
        preprocess_det_fp32_kernel<<<grid, block, 0, stream>>>(d_frame, d_params, d_out_fp32);
    }
}

}  // namespace floodwatch::kernels
