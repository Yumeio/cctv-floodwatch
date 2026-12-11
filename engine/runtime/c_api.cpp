#include "floodwatch/c_api.h"
#include "floodwatch/device_arena.hpp"
#include "floodwatch/flood_engine.hpp"
#include "floodwatch/kernels.hpp"
#include "floodwatch/types.hpp"

#include <cstring>

struct fw_arena_s {
    floodwatch::DeviceArena arena;
    explicit fw_arena_s(const floodwatch::ArenaConfig& cfg) : arena(cfg) {}
};

struct fw_engine_s {
    floodwatch::FloodEngine engine;
    explicit fw_engine_s(const floodwatch::EngineConfig& cfg) : engine(cfg) {}
};

extern "C" {

FW_API const char* fw_version(void) {
    return "0.4.0-phase4-cuda-trt10";
}

FW_API fw_arena_t* fw_arena_create(int32_t max_w, int32_t max_h, int32_t device_id) {
    try {
        floodwatch::ArenaConfig cfg{};
        if (max_w > 0) cfg.max_frame_width = max_w;
        if (max_h > 0) cfg.max_frame_height = max_h;
        cfg.device_id = device_id;
        return new fw_arena_s(cfg);
    } catch (...) {
        return nullptr;
    }
}

FW_API void fw_arena_destroy(fw_arena_t* arena) {
    delete arena;
}

FW_API size_t fw_arena_device_bytes(const fw_arena_t* arena) {
    return arena ? arena->arena.device_bytes() : 0;
}

FW_API int32_t fw_arena_malloc_count(const fw_arena_t* arena) {
    return arena ? arena->arena.malloc_count() : 0;
}

FW_API int32_t fw_quality_gate(
    fw_arena_t* handle,
    const fw_frame_view_t* frame,
    fw_quality_stats_t* out_stats
) {
    if (!handle || !frame || !frame->data || !out_stats) return -1;
    auto& a = handle->arena;
    const int32_t pitch = (frame->pitch > 0) ? frame->pitch : (frame->width * frame->channels);
    const size_t nbytes = static_cast<size_t>(pitch) * static_cast<size_t>(frame->height);
    if (nbytes > a.max_frame_bytes()) return -2;

    *a.h_frame_params = floodwatch::make_frame_params(
        frame->width, frame->height, frame->channels, pitch, frame->is_bgr
    );
    if (cudaMemcpy(a.d_frame_in, frame->data, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(a.d_frame_params, a.h_frame_params, sizeof(floodwatch::FrameParams), cudaMemcpyHostToDevice) != cudaSuccess) return -4;

    floodwatch::QualityConfig qcfg{};
    floodwatch::kernels::launch_quality_gate(
        a.d_frame_in, a.d_frame_params, a.d_quality_acc, a.d_quality_out, qcfg, nullptr
    );
    if (cudaMemcpy(out_stats, a.d_quality_out, sizeof(fw_quality_stats_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    return 0;
}

FW_API int32_t fw_preprocess_wp(
    fw_arena_t* handle,
    const fw_frame_view_t* frame,
    int32_t out_fp16,
    void* out_nchw_host
) {
    if (!handle || !frame || !frame->data || !out_nchw_host) return -1;
    auto& a = handle->arena;
    const int32_t pitch = (frame->pitch > 0) ? frame->pitch : (frame->width * frame->channels);
    const size_t nbytes = static_cast<size_t>(pitch) * static_cast<size_t>(frame->height);
    if (nbytes > a.max_frame_bytes()) return -2;

    *a.h_frame_params = floodwatch::make_frame_params(
        frame->width, frame->height, frame->channels, pitch, frame->is_bgr
    );
    if (cudaMemcpy(a.d_frame_in, frame->data, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(a.d_frame_params, a.h_frame_params, sizeof(floodwatch::FrameParams), cudaMemcpyHostToDevice) != cudaSuccess) return -4;

    floodwatch::kernels::launch_preprocess_wp(
        a.d_frame_in, a.d_frame_params, a.d_wp_in, a.d_wp_in_fp16, out_fp16 != 0, nullptr
    );
    const size_t elems = 3ull * floodwatch::kWpHeight * floodwatch::kWpWidth;
    if (out_fp16) {
        if (cudaMemcpy(out_nchw_host, a.d_wp_in_fp16, elems * sizeof(__half), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    } else {
        if (cudaMemcpy(out_nchw_host, a.d_wp_in, elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    }
    return 0;
}

FW_API int32_t fw_water_post(
    fw_arena_t* handle,
    const float* water_logits_host,
    int32_t height,
    int32_t width,
    float presence_logit,
    uint8_t* out_mask_host,
    fw_water_post_t* out_post
) {
    if (!handle || !water_logits_host || !out_post) return -1;
    if (static_cast<size_t>(height) * static_cast<size_t>(width) >
        static_cast<size_t>(floodwatch::kWpHeight) * floodwatch::kWpWidth) {
        return -2;
    }
    auto& a = handle->arena;
    const size_t total = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (cudaMemcpy(a.d_wp_water_logits, water_logits_host, total * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(a.d_wp_pres_logit, &presence_logit, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -4;

    floodwatch::FloodRuleConfig rule{};
    floodwatch::kernels::launch_water_post(
        a.d_wp_water_logits, a.d_wp_pres_logit, height, width,
        a.d_water_mask, a.d_water_count, a.d_water_post_out, rule, nullptr
    );
    if (out_mask_host) {
        if (cudaMemcpy(out_mask_host, a.d_water_mask, total * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    }
    if (cudaMemcpy(out_post, a.d_water_post_out, sizeof(fw_water_post_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -6;
    return 0;
}

FW_API int32_t fw_preprocess_det(
    fw_arena_t* handle,
    const fw_frame_view_t* frame,
    int32_t out_fp16,
    void* out_nchw_host
) {
    if (!handle || !frame || !frame->data || !out_nchw_host) return -1;
    auto& a = handle->arena;
    const int32_t pitch = (frame->pitch > 0) ? frame->pitch : (frame->width * frame->channels);
    const size_t nbytes = static_cast<size_t>(pitch) * static_cast<size_t>(frame->height);
    if (nbytes > a.max_frame_bytes()) return -2;

    *a.h_frame_params = floodwatch::make_frame_params(
        frame->width, frame->height, frame->channels, pitch, frame->is_bgr
    );
    if (cudaMemcpy(a.d_frame_in, frame->data, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(a.d_frame_params, a.h_frame_params, sizeof(floodwatch::FrameParams), cudaMemcpyHostToDevice) != cudaSuccess) return -4;

    floodwatch::kernels::launch_preprocess_det(
        a.d_frame_in, a.d_frame_params, a.d_det_in, a.d_det_in_fp16, out_fp16 != 0, nullptr
    );
    const size_t elems = 3ull * floodwatch::kDetHeight * floodwatch::kDetWidth;
    if (out_fp16) {
        if (cudaMemcpy(out_nchw_host, a.d_det_in_fp16, elems * sizeof(__half), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    } else {
        if (cudaMemcpy(out_nchw_host, a.d_det_in, elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    }
    return 0;
}

FW_API int32_t fw_yolo_decode_nms(
    fw_arena_t* handle,
    const float* raw_output_host,
    int32_t num_classes,
    int32_t num_anchors,
    int32_t frame_w,
    int32_t frame_h,
    float conf_thr,
    float nms_iou,
    fw_bbox_t* out_boxes,
    int32_t* out_num_boxes
) {
    if (!handle || !raw_output_host || !out_boxes || !out_num_boxes) return -1;
    auto& a = handle->arena;
    const size_t elems = static_cast<size_t>(4 + num_classes) * static_cast<size_t>(num_anchors);
    if (cudaMemcpy(a.d_det_raw_out, raw_output_host, elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -2;
    *a.h_frame_params = floodwatch::make_frame_params(frame_w, frame_h, 3, frame_w * 3, 0);
    if (cudaMemcpy(a.d_frame_params, a.h_frame_params, sizeof(floodwatch::FrameParams), cudaMemcpyHostToDevice) != cudaSuccess) return -3;

    floodwatch::DetectorConfig dcfg{};
    dcfg.conf_threshold = conf_thr;
    dcfg.nms_iou = nms_iou;
    floodwatch::ObjectTableConst table{};
    floodwatch::kernels::launch_yolo_decode_nms(
        a.d_det_raw_out, num_classes, num_anchors, a.d_frame_params,
        a.d_det_candidates, a.d_det_cand_count, a.d_boxes, a.d_num_boxes, a.d_groups,
        dcfg, table, nullptr
    );
    if (cudaMemcpy(out_num_boxes, a.d_num_boxes, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -4;
    if (*out_num_boxes > 0) {
        if (cudaMemcpy(out_boxes, a.d_boxes, static_cast<size_t>(*out_num_boxes) * sizeof(fw_bbox_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    }
    return 0;
}

FW_API int32_t fw_roi_rgbm_geom(
    fw_arena_t* handle,
    const fw_frame_view_t* frame,
    const uint8_t* water_mask_host,
    int32_t mask_w,
    int32_t mask_h,
    const fw_bbox_t* boxes,
    int32_t num_boxes,
    int32_t out_fp16,
    void* out_roi_host,
    float* out_geom_host
) {
    if (!handle || !frame || !frame->data || !out_roi_host || !out_geom_host) return -1;
    auto& a = handle->arena;
    const int32_t n = (num_boxes < 0) ? 0 : (num_boxes > floodwatch::kMaxObjects ? floodwatch::kMaxObjects : num_boxes);
    if (n == 0) return 0;

    const int32_t pitch = (frame->pitch > 0) ? frame->pitch : (frame->width * frame->channels);
    const size_t fbytes = static_cast<size_t>(pitch) * static_cast<size_t>(frame->height);
    if (fbytes > a.max_frame_bytes()) return -2;

    *a.h_frame_params = floodwatch::make_frame_params(
        frame->width, frame->height, frame->channels, pitch, frame->is_bgr
    );
    a.h_frame_params->mask_width = mask_w;
    a.h_frame_params->mask_height = mask_h;

    if (cudaMemcpy(a.d_frame_in, frame->data, fbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (cudaMemcpy(a.d_frame_params, a.h_frame_params, sizeof(floodwatch::FrameParams), cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    if (cudaMemcpy(a.d_boxes, boxes, static_cast<size_t>(n) * sizeof(floodwatch::BBox), cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(a.d_num_boxes, &n, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    const uint8_t* d_mask_ptr = nullptr;
    if (water_mask_host && mask_w > 0 && mask_h > 0) {
        if (cudaMemcpy(a.d_water_mask, water_mask_host, static_cast<size_t>(mask_w) * mask_h, cudaMemcpyHostToDevice) != cudaSuccess) return -7;
        d_mask_ptr = a.d_water_mask;
    }

    floodwatch::RoiGeomConfig rcfg{};
    rcfg.out_fp16 = out_fp16 ? 1 : 0;
    floodwatch::kernels::launch_roi_rgbm_geom(
        a.d_frame_in, d_mask_ptr, a.d_frame_params, a.d_boxes, a.d_num_boxes, n,
        a.d_roi_rgbm, a.d_roi_rgbm_fp16, a.d_geom, rcfg, nullptr
    );
    const size_t roi_elems = static_cast<size_t>(n) * 4ull * floodwatch::kRoiSize * floodwatch::kRoiSize;
    if (out_fp16) {
        if (cudaMemcpy(out_roi_host, a.d_roi_rgbm_fp16, roi_elems * sizeof(__half), cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    } else {
        if (cudaMemcpy(out_roi_host, a.d_roi_rgbm, roi_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    }
    if (cudaMemcpy(out_geom_host, a.d_geom, static_cast<size_t>(n) * floodwatch::kGeomDim * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    return 0;
}

FW_API int32_t fw_depth_fusion(
    fw_arena_t* handle,
    const float* probs_or_logits_host,
    const fw_bbox_t* boxes,
    int32_t num_boxes,
    int32_t frame_w,
    int32_t frame_h,
    float water_fraction,
    int32_t is_flooded_in,
    int32_t input_is_logits,
    fw_depth_estimate_t* out_depth
) {
    if (!handle || !out_depth) return -1;
    auto& a = handle->arena;
    const int32_t n = (num_boxes < 0) ? 0 : (num_boxes > floodwatch::kMaxObjects ? floodwatch::kMaxObjects : num_boxes);
    if (n > 0) {
        if (!probs_or_logits_host || !boxes) return -2;
        if (cudaMemcpy(a.d_probs, probs_or_logits_host, static_cast<size_t>(n) * floodwatch::kNumBins * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
        if (cudaMemcpy(a.d_boxes, boxes, static_cast<size_t>(n) * sizeof(floodwatch::BBox), cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    }

    floodwatch::DepthFusionConfig dcfg{};
    dcfg.input_is_logits = input_is_logits;
    floodwatch::ObjectTableConst table{};
    floodwatch::kernels::launch_depth_fusion_standalone(
        a.d_probs, a.d_boxes, n, frame_w, frame_h, water_fraction, is_flooded_in,
        a.d_cdf_basis, a.d_cdf_basis_large, a.d_depth_out, dcfg, table, nullptr
    );
    if (cudaMemcpy(out_depth, a.d_depth_out, sizeof(fw_depth_estimate_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    return 0;
}

FW_API fw_engine_t* fw_engine_create(const fw_engine_options_t* opts) {
    try {
        floodwatch::EngineConfig cfg{};
        if (opts) {
            if (opts->models_dir && *opts->models_dir) cfg.models_dir = opts->models_dir;
            if (opts->trt_lib_dir && *opts->trt_lib_dir) cfg.trt_lib_dir = opts->trt_lib_dir;
            cfg.device_id = opts->device_id;
            cfg.enable_early_exit = (opts->enable_early_exit != 0);
            cfg.enable_temporal = (opts->enable_temporal != 0);
            cfg.enable_cuda_graphs = (opts->enable_cuda_graphs != 0);
            if (opts->max_frame_width > 0) cfg.max_frame_width = opts->max_frame_width;
            if (opts->max_frame_height > 0) cfg.max_frame_height = opts->max_frame_height;
        }
        return new fw_engine_s(cfg);
    } catch (...) {
        return nullptr;
    }
}

FW_API void fw_engine_destroy(fw_engine_t* engine) {
    delete engine;
}

FW_API int32_t fw_engine_process_frame(
    fw_engine_t* engine,
    const fw_frame_view_t* frame,
    double t_sec,
    fw_flood_result_t* out_result
) {
    if (!engine || !frame || !out_result) return -1;
    try {
        floodwatch::FrameView fv{};
        fv.data = frame->data;
        fv.width = frame->width;
        fv.height = frame->height;
        fv.channels = frame->channels;
        fv.pitch = frame->pitch;
        fv.is_bgr = frame->is_bgr;
        const floodwatch::FloodResult r = engine->engine.process_frame(fv, t_sec);
        std::memset(out_result, 0, sizeof(fw_flood_result_t));
        std::memcpy(&out_result->quality, &r.quality, sizeof(fw_quality_stats_t));
        std::memcpy(&out_result->water, &r.water, sizeof(fw_water_post_t));
        std::memcpy(&out_result->depth, &r.depth, sizeof(fw_depth_estimate_t));
        const int32_t nb = (r.num_boxes > floodwatch::kMaxObjects) ? floodwatch::kMaxObjects : r.num_boxes;
        for (int32_t i = 0; i < nb; ++i) {
            std::memcpy(&out_result->boxes[i], &r.boxes[i], sizeof(fw_bbox_t));
        }
        out_result->num_boxes = nb;
        out_result->is_flooded = r.is_flooded;
        out_result->abstained = r.abstained;
        out_result->abstain_reason = r.abstain_reason;
        out_result->early_exit = r.early_exit;
        out_result->level_id = r.level_id;
        out_result->display_level_id = r.display_level_id;
        out_result->estimate_cm = r.estimate_cm;
        out_result->smoothed_cm = r.smoothed_cm;
        out_result->has_depth = r.has_depth;
        out_result->total_ms = r.total_ms;
        out_result->graph_a_ms = r.graph_a_ms;
        out_result->graph_b_ms = r.graph_b_ms;
        return 0;
    } catch (...) {
        return -2;
    }
}

FW_API void fw_engine_reset_temporal(fw_engine_t* engine) {
    if (engine) engine->engine.reset_temporal();
}

}  // extern "C"
