#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "floodwatch/device_arena.hpp"
#include "floodwatch/kernels.hpp"
#include "floodwatch/types.hpp"

using namespace floodwatch;

namespace {

template <typename Fn>
double bench_us(const char* name, cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(stream);

    std::vector<float> samples_ms(iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&samples_ms[i], ev0, ev1);
    }

    std::sort(samples_ms.begin(), samples_ms.end());
    double sum = 0.0;
    for (float v : samples_ms) sum += v;
    const double mean_us = (sum / iters) * 1000.0;
    const double p50_us = samples_ms[iters / 2] * 1000.0;
    const double p95_us = samples_ms[static_cast<size_t>(iters * 0.95)] * 1000.0;
    const double min_us = samples_ms.front() * 1000.0;

    std::printf(
        "  %-34s  mean=%7.1f us   p50=%7.1f us   p95=%7.1f us   min=%7.1f us\n",
        name, mean_us, p50_us, p95_us, min_us
    );
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return mean_us;
}

}  // namespace

int main(int argc, char** argv) {
    int frame_w = 1280;
    int frame_h = 720;
    int iters = 300;
    if (argc >= 3) {
        frame_w = std::atoi(argv[1]);
        frame_h = std::atoi(argv[2]);
    }
    if (argc >= 4) {
        iters = std::atoi(argv[3]);
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("=== FloodWatch Phase 4 CUDA Kernel Microbenchmark ===\n");
    std::printf("GPU: %s (SM %d.%d) | Frame: %dx%d RGB | Iters: %d\n",
                prop.name, prop.major, prop.minor, frame_w, frame_h, iters);

    ArenaConfig acfg{};
    acfg.max_frame_width = std::max(frame_w, 1920);
    acfg.max_frame_height = std::max(frame_h, 1080);
    DeviceArena arena(acfg);
    std::printf("DeviceArena: %.2f MB device slab (%d cudaMalloc), %.2f MB pinned host slab\n\n",
                arena.device_bytes() / (1024.0 * 1024.0),
                arena.malloc_count(),
                arena.host_pinned_bytes() / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    // Seed synthetic frame, logits, raw detector output, boxes, and submergence logits
    const size_t fbytes = static_cast<size_t>(frame_w) * frame_h * 3;
    for (size_t i = 0; i < fbytes; ++i) arena.h_frame_staging[i] = static_cast<uint8_t>((i * 37) & 0xFF);
    *arena.h_frame_params = make_frame_params(frame_w, frame_h, 3, frame_w * 3, 1);
    cudaMemcpyAsync(arena.d_frame_in, arena.h_frame_staging, fbytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(arena.d_frame_params, arena.h_frame_params, sizeof(FrameParams), cudaMemcpyHostToDevice, stream);

    // Seed realistic YOLO output (20 candidates -> ~6 surviving boxes)
    std::vector<float> h_raw((4 + kDetNumClasses) * kDetAnchors, 0.0f);
    for (int i = 0; i < 16; ++i) {
        const int a = i * 200 + 10;
        h_raw[0 * kDetAnchors + a] = 80.0f + (i % 4) * 100.0f;
        h_raw[1 * kDetAnchors + a] = 100.0f + (i / 4) * 90.0f;
        h_raw[2 * kDetAnchors + a] = 70.0f;
        h_raw[3 * kDetAnchors + a] = 110.0f;
        h_raw[(4 + (i % 6)) * kDetAnchors + a] = 0.55f + 0.02f * i;
    }
    cudaMemcpyAsync(arena.d_det_raw_out, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

    // Seed realistic water logits (30% wet)
    std::vector<float> h_wlog(kWpHeight * kWpWidth, -2.0f);
    for (int y = kWpHeight / 2; y < kWpHeight; ++y) {
        for (int x = 0; x < kWpWidth; ++x) h_wlog[y * kWpWidth + x] = 2.0f;
    }
    float h_plog = 3.0f;
    cudaMemcpyAsync(arena.d_wp_water_logits, h_wlog.data(), h_wlog.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(arena.d_wp_pres_logit, &h_plog, sizeof(float), cudaMemcpyHostToDevice, stream);

    // Seed submergence logits
    std::vector<float> h_slog(kMaxObjects * kNumBins, -4.0f);
    for (int i = 0; i < kMaxObjects; ++i) h_slog[i * kNumBins + (5 + (i % 6))] = 3.5f;
    cudaMemcpyAsync(arena.d_sub_logits, h_slog.data(), h_slog.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    QualityConfig qcfg{};
    FloodRuleConfig rcfg{};
    DetectorConfig dcfg{};
    ObjectTableConst table{};
    RoiGeomConfig roi_fp32{};
    roi_fp32.out_fp16 = 0;
    RoiGeomConfig roi_fp16{};
    roi_fp16.out_fp16 = 1;
    DepthFusionConfig fcfg{};
    fcfg.input_is_logits = 1;

    const double t_quality = bench_us("quality_gate_fused", stream, 30, iters, [&]() {
        kernels::launch_quality_gate(arena.d_frame_in, arena.d_frame_params, arena.d_quality_acc, arena.d_quality_out, qcfg, stream);
    });
    const double t_wp_fp16 = bench_us("preprocess_wp (FP16 half2)", stream, 30, iters, [&]() {
        kernels::launch_preprocess_wp(arena.d_frame_in, arena.d_frame_params, arena.d_wp_in, arena.d_wp_in_fp16, true, stream);
    });
    const double t_wp_fp32 = bench_us("preprocess_wp (FP32 float4)", stream, 30, iters, [&]() {
        kernels::launch_preprocess_wp(arena.d_frame_in, arena.d_frame_params, arena.d_wp_in, arena.d_wp_in_fp16, false, stream);
    });
    const double t_water_post = bench_us("water_post_reduce", stream, 30, iters, [&]() {
        kernels::launch_water_post(arena.d_wp_water_logits, arena.d_wp_pres_logit, kWpHeight, kWpWidth, arena.d_water_mask, arena.d_water_count, arena.d_water_post_out, rcfg, stream);
    });
    const double t_det_fp16 = bench_us("preprocess_det (FP16 half2)", stream, 30, iters, [&]() {
        kernels::launch_preprocess_det(arena.d_frame_in, arena.d_frame_params, arena.d_det_in, arena.d_det_in_fp16, true, stream);
    });
    const double t_det_fp32 = bench_us("preprocess_det (FP32 float4)", stream, 30, iters, [&]() {
        kernels::launch_preprocess_det(arena.d_frame_in, arena.d_frame_params, arena.d_det_in, arena.d_det_in_fp16, false, stream);
    });
    const double t_yolo_nms = bench_us("yolo_decode_nms_fused", stream, 30, iters, [&]() {
        kernels::launch_yolo_decode_nms(arena.d_det_raw_out, kDetNumClasses, kDetAnchors, arena.d_frame_params, arena.d_det_candidates, arena.d_det_cand_count, arena.d_boxes, arena.d_num_boxes, arena.d_groups, dcfg, table, stream);
    });
    const double t_roi_fp16 = bench_us("roi_rgbm_geom (N=12 FP16)", stream, 30, iters, [&]() {
        kernels::launch_roi_rgbm_geom(arena.d_frame_in, arena.d_water_mask, arena.d_frame_params, arena.d_boxes, arena.d_num_boxes, kMaxObjects, arena.d_roi_rgbm, arena.d_roi_rgbm_fp16, arena.d_geom, roi_fp16, stream);
    });
    const double t_roi_fp32 = bench_us("roi_rgbm_geom (N=12 FP32)", stream, 30, iters, [&]() {
        kernels::launch_roi_rgbm_geom(arena.d_frame_in, arena.d_water_mask, arena.d_frame_params, arena.d_boxes, arena.d_num_boxes, kMaxObjects, arena.d_roi_rgbm, arena.d_roi_rgbm_fp16, arena.d_geom, roi_fp32, stream);
    });
    const double t_depth_fusion = bench_us("analytical_depth_fusion", stream, 30, iters, [&]() {
        kernels::launch_depth_fusion(arena.d_sub_logits, arena.d_boxes, arena.d_num_boxes, arena.d_frame_params, arena.d_water_post_out, arena.d_cdf_basis, arena.d_cdf_basis_large, arena.d_depth_out, fcfg, table, stream);
    });

    const double total_fp16_ms = (t_quality + t_wp_fp16 + t_water_post + t_det_fp16 + t_yolo_nms + t_roi_fp16 + t_depth_fusion) / 1000.0;
    const double total_fp32_ms = (t_quality + t_wp_fp32 + t_water_post + t_det_fp32 + t_yolo_nms + t_roi_fp32 + t_depth_fusion) / 1000.0;

    std::printf("\n--- Summary ---\n");
    std::printf("  Total (FP16 half2 IO):  %.3f ms  [Gate < 1.500 ms: %s]\n",
                total_fp16_ms, total_fp16_ms < 1.5 ? "PASS" : "FAIL");
    std::printf("  Total (FP32 float4 IO): %.3f ms  [Gate < 1.500 ms: %s]\n",
                total_fp32_ms, total_fp32_ms < 1.5 ? "PASS" : "FAIL");

    cudaStreamDestroy(stream);
    return (total_fp16_ms < 1.5 && total_fp32_ms < 1.5) ? 0 : 1;
}
