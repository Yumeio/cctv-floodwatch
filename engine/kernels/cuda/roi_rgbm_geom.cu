#include "floodwatch/kernels.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace floodwatch::kernels {

namespace {

inline constexpr float kInv255 = 1.0f / 255.0f;
inline constexpr float kMeanR = 0.485f, kMeanG = 0.456f, kMeanB = 0.406f;
inline constexpr float kInvStdR = 1.0f / 0.229f, kInvStdG = 1.0f / 0.224f, kInvStdB = 1.0f / 0.225f;

__device__ __forceinline__ int warp_reduce_sum_i(int v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int block_reduce_sum_i(int val, int* s_warp) {
    val = warp_reduce_sum_i(val);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    int total = 0;
    if (wid == 0) {
        total = (lane < 8) ? s_warp[lane] : 0;
        total = warp_reduce_sum_i(total);
    }
    return total;
}

// Keys cubic convolution kernel (a = -0.5, exact match to PIL Image.Resampling.BICUBIC)
__device__ __forceinline__ float cubic_weight(float x) {
    const float ax = fabsf(x);
    if (ax < 1.0f) {
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ void load_crop_rgb(
    const uint8_t* __restrict__ frame,
    int32_t cx,
    int32_t cy,
    int32_t ca,
    int32_t cb,
    int32_t cc,
    int32_t cd,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr,
    float& r,
    float& g,
    float& b
) {
    const int32_t x = max(ca, min(cc - 1, cx));
    const int32_t y = max(cb, min(cd - 1, cy));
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

__device__ __forceinline__ void sample_crop_pixel(
    const uint8_t* __restrict__ frame,
    float fx_crop,
    float fy_crop,
    int32_t ca,
    int32_t cb,
    int32_t cc,
    int32_t cd,
    int32_t pitch,
    int32_t channels,
    int32_t is_bgr,
    int32_t use_bicubic,
    float& out_r,
    float& out_g,
    float& out_b
) {
    const float sx = static_cast<float>(ca) + fx_crop;
    const float sy = static_cast<float>(cb) + fy_crop;

    if (!use_bicubic) {
        const int32_t x0 = static_cast<int32_t>(floorf(sx));
        const int32_t y0 = static_cast<int32_t>(floorf(sy));
        const float dx = sx - static_cast<float>(x0);
        const float dy = sy - static_cast<float>(y0);
        float r00, g00, b00, r10, g10, b10, r01, g01, b01, r11, g11, b11;
        load_crop_rgb(frame, x0, y0, ca, cb, cc, cd, pitch, channels, is_bgr, r00, g00, b00);
        load_crop_rgb(frame, x0 + 1, y0, ca, cb, cc, cd, pitch, channels, is_bgr, r10, g10, b10);
        load_crop_rgb(frame, x0, y0 + 1, ca, cb, cc, cd, pitch, channels, is_bgr, r01, g01, b01);
        load_crop_rgb(frame, x0 + 1, y0 + 1, ca, cb, cc, cd, pitch, channels, is_bgr, r11, g11, b11);
        const float w00 = (1.0f - dx) * (1.0f - dy);
        const float w10 = dx * (1.0f - dy);
        const float w01 = (1.0f - dx) * dy;
        const float w11 = dx * dy;
        out_r = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11;
        out_g = w00 * g00 + w10 * g10 + w01 * g01 + w11 * g11;
        out_b = w00 * b00 + w10 * b10 + w01 * b01 + w11 * b11;
        return;
    }

    // 4x4 Catmull-Rom bicubic interpolation
    const int32_t ix = static_cast<int32_t>(floorf(sx));
    const int32_t iy = static_cast<int32_t>(floorf(sy));
    const float dx = sx - static_cast<float>(ix);
    const float dy = sy - static_cast<float>(iy);

    float wx[4], wy[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wx[i] = cubic_weight(dx - static_cast<float>(i - 1));
        wy[i] = cubic_weight(dy - static_cast<float>(i - 1));
    }

    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float wj = wy[j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w = wj * wx[i];
            float r, g, b;
            load_crop_rgb(frame, ix + i - 1, iy + j - 1, ca, cb, cc, cd, pitch, channels, is_bgr, r, g, b);
            sr = fmaf(w, r, sr);
            sg = fmaf(w, g, sg);
            sb = fmaf(w, b, sb);
            sw += w;
        }
    }
    const float inv_w = (sw > 1e-6f) ? (1.0f / sw) : 1.0f;
    out_r = fminf(fmaxf(sr * inv_w, 0.0f), 255.0f);
    out_g = fminf(fmaxf(sg * inv_w, 0.0f), 255.0f);
    out_b = fminf(fmaxf(sb * inv_w, 0.0f), 255.0f);
}

// Sample water_mask (mh x mw) using nearest-neighbor mapped from full-frame integer coords (px, py)
__device__ __forceinline__ uint8_t sample_mask_at_frame_xy(
    const uint8_t* __restrict__ water_mask,
    int32_t px,
    int32_t py,
    int32_t W,
    int32_t H,
    int32_t mw,
    int32_t mh
) {
    if (water_mask == nullptr || mw <= 0 || mh <= 0) return 0u;
    int32_t mx = static_cast<int32_t>((static_cast<int64_t>(px) * mw) / max(W, 1));
    int32_t my = static_cast<int32_t>((static_cast<int64_t>(py) * mh) / max(H, 1));
    mx = max(0, min(mw - 1, mx));
    my = max(0, min(mh - 1, my));
    return (water_mask[static_cast<size_t>(my) * mw + mx] > 0u) ? 1u : 0u;
}

// Multi-CTA per object slot (gridDim.x = max_slots, gridDim.y = kStrips) for full SM occupancy
__global__ void roi_rgbm_geom_kernel(
    const uint8_t* __restrict__ d_frame,
    const uint8_t* __restrict__ d_water_mask,
    const FrameParams* __restrict__ d_params,
    BBox* __restrict__ d_boxes,
    const int32_t* __restrict__ d_num_boxes,
    float* __restrict__ d_roi_fp32,
    __half* __restrict__ d_roi_fp16,
    float* __restrict__ d_geom,
    RoiGeomConfig cfg
) {
    const int b = blockIdx.x;
    const int strip = blockIdx.y;
    const int n_strips = gridDim.y;
    const int tid = threadIdx.x;  // 0..255
    const int32_t n_valid = *d_num_boxes;

    if (b >= n_valid) {
        if (strip == 0 && tid < kGeomDim) d_geom[b * kGeomDim + tid] = 0.0f;
        return;
    }

    const int32_t W = d_params->width;
    const int32_t H = d_params->height;
    const int32_t pitch = d_params->pitch;
    const int32_t channels = d_params->channels;
    const int32_t is_bgr = d_params->is_bgr;
    const int32_t mw = d_params->mask_width;
    const int32_t mh = d_params->mask_height;

    const BBox box = d_boxes[b];
    const float bw = fmaxf(box.x2 - box.x1, 1.0f);
    const float bh = fmaxf(box.y2 - box.y1, 1.0f);

    // ------------------------------------------------------------------
    // Part 1: 5D geometry via parallel warp reductions (only strip 0)
    // ------------------------------------------------------------------
    __shared__ int s_warp[8];
    __shared__ float s_wc;
    __shared__ float s_bwr;

    if (strip == 0) {
        if (d_water_mask != nullptr && mw > 0 && mh > 0) {
            const int32_t sy0 = max(0, min(H - 1, static_cast<int32_t>(llroundf(box.y2 - 0.08f * bh))));
            const int32_t sy1 = max(sy0 + 1, min(H, static_cast<int32_t>(llroundf(box.y2 + fmaxf(4.0f, 0.04f * bh)))));
            const int32_t sx0 = max(0, min(W - 1, static_cast<int32_t>(llroundf(box.x1 + 0.08f * bw))));
            const int32_t sx1 = max(sx0 + 1, min(W, static_cast<int32_t>(llroundf(box.x2 - 0.08f * bw))));
            const int32_t sw = max(0, sx1 - sx0);
            const int32_t sh = max(0, sy1 - sy0);
            const int32_t s_total = sw * sh;

            int loc_wet = 0;
            for (int idx = tid; idx < s_total; idx += blockDim.x) {
                const int32_t py = sy0 + (idx / sw);
                const int32_t px = sx0 + (idx % sw);
                loc_wet += static_cast<int>(sample_mask_at_frame_xy(d_water_mask, px, py, W, H, mw, mh));
            }
            const int sum_wc = block_reduce_sum_i(loc_wet, s_warp);
            if (tid == 0) {
                s_wc = (s_total > 0) ? (static_cast<float>(sum_wc) / static_cast<float>(s_total)) : 0.5f;
            }
            __syncthreads();

            const float msx = static_cast<float>(mw) / fmaxf(static_cast<float>(W), 1.0f);
            const float msy = static_cast<float>(mh) / fmaxf(static_cast<float>(H), 1.0f);
            const int32_t bx0 = max(0, min(mw - 1, static_cast<int32_t>(llroundf(box.x1 * msx))));
            const int32_t by0 = max(0, min(mh - 1, static_cast<int32_t>(llroundf(box.y1 * msy))));
            const int32_t bx1 = max(bx0 + 1, min(mw, static_cast<int32_t>(llroundf(box.x2 * msx))));
            const int32_t by1 = max(by0 + 1, min(mh, static_cast<int32_t>(llroundf(box.y2 * msy))));
            const int32_t b_w = max(0, bx1 - bx0);
            const int32_t b_h = max(0, by1 - by0);
            const int32_t b_total = b_w * b_h;

            int loc_bwr = 0;
            for (int idx = tid; idx < b_total; idx += blockDim.x) {
                const int32_t my = by0 + (idx / b_w);
                const int32_t mx = bx0 + (idx % b_w);
                loc_bwr += (d_water_mask[static_cast<size_t>(my) * mw + mx] > 0u) ? 1 : 0;
            }
            const int sum_bwr = block_reduce_sum_i(loc_bwr, s_warp);
            if (tid == 0) {
                s_bwr = (b_total > 0) ? (static_cast<float>(sum_bwr) / static_cast<float>(b_total)) : s_wc;
            }
        } else if (tid == 0) {
            s_wc = 0.5f;
            s_bwr = 0.5f;
        }
        __syncthreads();

        if (tid == 0) {
            const float wc = s_wc;
            const float bwr = s_bwr;
            d_geom[b * kGeomDim + 0] = bw / bh;
            d_geom[b * kGeomDim + 1] = bh / fmaxf(static_cast<float>(H), 1.0f);
            d_geom[b * kGeomDim + 2] = wc;
            d_geom[b * kGeomDim + 3] = box.y2 / fmaxf(static_cast<float>(H), 1.0f);
            d_geom[b * kGeomDim + 4] = bwr;
            d_boxes[b].water_contact = (d_water_mask != nullptr) ? wc : -1.0f;
            d_boxes[b].box_water_ratio = bwr;
        }
    }

    // ------------------------------------------------------------------
    // Part 2: Square crop box + fused RGBM [4, 224, 224] resize & norm
    // ------------------------------------------------------------------
    // Exact match to core/geometry.py::square_crop_box
    const float side = fmaxf(bw, bh) * (1.0f + 2.0f * cfg.head_context);
    const float cx = 0.5f * (box.x1 + box.x2);
    const float cy = 0.5f * (box.y1 + box.y2);
    const int32_t ca = max(0, static_cast<int32_t>(cx - 0.5f * side));
    const int32_t cb = max(0, static_cast<int32_t>(cy - 0.5f * side));
    const int32_t cc = min(W, static_cast<int32_t>(cx + 0.5f * side));
    const int32_t cd = min(H, static_cast<int32_t>(cy + 0.5f * side));
    const int32_t crop_w = max(1, cc - ca);
    const int32_t crop_h = max(1, cd - cb);

    // Mask crop bounds on d_water_mask matching _crop_mask + ImageOps.fit (center square crop)
    const float msx = static_cast<float>(mw) / fmaxf(static_cast<float>(W), 1.0f);
    const float msy = static_cast<float>(mh) / fmaxf(static_cast<float>(H), 1.0f);
    const int32_t mx0 = max(0, min(mw - 1, static_cast<int32_t>(llroundf(static_cast<float>(ca) * msx))));
    const int32_t my0 = max(0, min(mh - 1, static_cast<int32_t>(llroundf(static_cast<float>(cb) * msy))));
    const int32_t mx1 = max(mx0 + 1, min(mw, static_cast<int32_t>(llroundf(static_cast<float>(cc) * msx))));
    const int32_t my1 = max(my0 + 1, min(mh, static_cast<int32_t>(llroundf(static_cast<float>(cd) * msy))));
    const int32_t mcw = max(1, mx1 - mx0);
    const int32_t mch = max(1, my1 - my0);
    // ImageOps.fit(..., (S, S), centering=(0.5, 0.5)) crops the longer axis to a centered square
    const int32_t m_side = min(mcw, mch);
    const float m_off_x = static_cast<float>(mx0) + 0.5f * static_cast<float>(mcw - m_side);
    const float m_off_y = static_cast<float>(my0) + 0.5f * static_cast<float>(mch - m_side);

    const int32_t S = cfg.roi_size;  // 224
    const float scale_x = static_cast<float>(crop_w) / static_cast<float>(S);
    const float scale_y = static_cast<float>(crop_h) / static_cast<float>(S);
    const float m_scale = static_cast<float>(m_side) / static_cast<float>(S);

    const size_t plane_sz = static_cast<size_t>(S) * static_cast<size_t>(S);
    const int32_t rows_per_strip = (S + n_strips - 1) / n_strips;
    const int32_t y_start = strip * rows_per_strip;
    const int32_t y_end = min(S, y_start + rows_per_strip);

    if (cfg.out_fp16) {
        // 2 pixels per iteration -> coalesced half2 stores across assigned row strip
        const int32_t pairs_per_row = S / 2;
        const int32_t strip_pairs = max(0, y_end - y_start) * pairs_per_row;
        const size_t base_h2 = static_cast<size_t>(b) * 4ull * (plane_sz / 2);
        __half2* out2 = reinterpret_cast<__half2*>(d_roi_fp16) + base_h2;
        const size_t ph2 = plane_sz / 2;

        for (int loc = tid; loc < strip_pairs; loc += blockDim.x) {
            const int oy = y_start + (loc / pairs_per_row);
            const int px2 = loc % pairs_per_row;
            const int idx2 = oy * pairs_per_row + px2;
            const int ox0 = px2 * 2;
            const float fy = (static_cast<float>(oy) + 0.5f) * scale_y - 0.5f;

            float r0, g0, b0, r1, g1, b1;
            sample_crop_pixel(d_frame, (static_cast<float>(ox0) + 0.5f) * scale_x - 0.5f, fy, ca, cb, cc, cd, pitch, channels, is_bgr, cfg.use_bicubic, r0, g0, b0);
            sample_crop_pixel(d_frame, (static_cast<float>(ox0 + 1) + 0.5f) * scale_x - 0.5f, fy, ca, cb, cc, cd, pitch, channels, is_bgr, cfg.use_bicubic, r1, g1, b1);

            float m0 = 0.0f, m1 = 0.0f;
            if (d_water_mask != nullptr && mw > 0 && mh > 0) {
                const int32_t smy = max(0, min(mh - 1, static_cast<int32_t>(floorf(m_off_y + (static_cast<float>(oy) + 0.5f) * m_scale))));
                const int32_t smx0 = max(0, min(mw - 1, static_cast<int32_t>(floorf(m_off_x + (static_cast<float>(ox0) + 0.5f) * m_scale))));
                const int32_t smx1 = max(0, min(mw - 1, static_cast<int32_t>(floorf(m_off_x + (static_cast<float>(ox0 + 1) + 0.5f) * m_scale))));
                m0 = (d_water_mask[static_cast<size_t>(smy) * mw + smx0] > 0u) ? 1.0f : 0.0f;
                m1 = (d_water_mask[static_cast<size_t>(smy) * mw + smx1] > 0u) ? 1.0f : 0.0f;
            }

            out2[0 * ph2 + idx2] = __floats2half2_rn((r0 * kInv255 - kMeanR) * kInvStdR, (r1 * kInv255 - kMeanR) * kInvStdR);
            out2[1 * ph2 + idx2] = __floats2half2_rn((g0 * kInv255 - kMeanG) * kInvStdG, (g1 * kInv255 - kMeanG) * kInvStdG);
            out2[2 * ph2 + idx2] = __floats2half2_rn((b0 * kInv255 - kMeanB) * kInvStdB, (b1 * kInv255 - kMeanB) * kInvStdB);
            out2[3 * ph2 + idx2] = __floats2half2_rn(m0, m1);
        }
    } else {
        // 4 pixels per iteration -> 128-bit float4 coalesced stores across assigned row strip
        const int32_t quads_per_row = S / 4;
        const int32_t strip_quads = max(0, y_end - y_start) * quads_per_row;
        const size_t base_q = static_cast<size_t>(b) * 4ull * (plane_sz / 4);
        float4* out4 = reinterpret_cast<float4*>(d_roi_fp32) + base_q;
        const size_t pq = plane_sz / 4;

        for (int loc = tid; loc < strip_quads; loc += blockDim.x) {
            const int oy = y_start + (loc / quads_per_row);
            const int qx = loc % quads_per_row;
            const int iq = oy * quads_per_row + qx;
            const int ox0 = qx * 4;
            const float fy = (static_cast<float>(oy) + 0.5f) * scale_y - 0.5f;
            const int32_t smy = (d_water_mask != nullptr && mh > 0)
                                    ? max(0, min(mh - 1, static_cast<int32_t>(floorf(m_off_y + (static_cast<float>(oy) + 0.5f) * m_scale))))
                                    : 0;

            float4 rv, gv, bv, mv;
            float* ra = reinterpret_cast<float*>(&rv);
            float* ga = reinterpret_cast<float*>(&gv);
            float* ba = reinterpret_cast<float*>(&bv);
            float* ma = reinterpret_cast<float*>(&mv);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float r, g, b;
                sample_crop_pixel(
                    d_frame, (static_cast<float>(ox0 + i) + 0.5f) * scale_x - 0.5f, fy,
                    ca, cb, cc, cd, pitch, channels, is_bgr, cfg.use_bicubic, r, g, b
                );
                ra[i] = (r * kInv255 - kMeanR) * kInvStdR;
                ga[i] = (g * kInv255 - kMeanG) * kInvStdG;
                ba[i] = (b * kInv255 - kMeanB) * kInvStdB;
                if (d_water_mask != nullptr && mw > 0 && mh > 0) {
                    const int32_t smx = max(0, min(mw - 1, static_cast<int32_t>(floorf(m_off_x + (static_cast<float>(ox0 + i) + 0.5f) * m_scale))));
                    ma[i] = (d_water_mask[static_cast<size_t>(smy) * mw + smx] > 0u) ? 1.0f : 0.0f;
                } else {
                    ma[i] = 0.0f;
                }
            }
            out4[0 * pq + iq] = rv;
            out4[1 * pq + iq] = gv;
            out4[2 * pq + iq] = bv;
            out4[3 * pq + iq] = mv;
        }
    }
}

}  // namespace

void launch_roi_rgbm_geom(
    const uint8_t* d_frame,
    const uint8_t* d_water_mask,
    const FrameParams* d_params,
    BBox* d_boxes,
    const int32_t* d_num_boxes,
    int32_t max_slots,
    float* d_roi_fp32,
    __half* d_roi_fp16,
    float* d_geom,
    const RoiGeomConfig& cfg,
    cudaStream_t stream
) {
    if (max_slots <= 0) return;
    // 4 row-strips per object slot -> 48 CTAs for N=12, saturating all 16 SMs on RTX 3050!
    const dim3 grid(max_slots, 4);
    roi_rgbm_geom_kernel<<<grid, 256, 0, stream>>>(
        d_frame, d_water_mask, d_params, d_boxes, d_num_boxes, d_roi_fp32, d_roi_fp16, d_geom, cfg
    );
}

}  // namespace floodwatch::kernels
