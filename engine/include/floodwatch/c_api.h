#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(FLOODWATCH_BUILD_SHARED)
    #define FW_API __declspec(dllexport)
  #elif defined(FLOODWATCH_USE_SHARED)
    #define FW_API __declspec(dllimport)
  #else
    #define FW_API
  #endif
#else
  #define FW_API __attribute__((visibility("default")))
#endif

// Opaque handles
typedef struct fw_engine_s fw_engine_t;
typedef struct fw_arena_s fw_arena_t;

// C-compatible result & input structs (binary-compatible with floodwatch:: PODs)
typedef struct fw_frame_view_s {
    const uint8_t* data;
    int32_t width;
    int32_t height;
    int32_t channels;
    int32_t pitch;
    int32_t is_bgr;
} fw_frame_view_t;

typedef struct fw_quality_stats_s {
    float brightness_mean;
    float brightness_var;
    float contrast_std;
    float laplacian_var;
    float dark_fraction;
    float edge_density;
    uint32_t flags;
    int32_t hard_reject;
    int32_t is_night;
    int32_t _pad;
} fw_quality_stats_t;

typedef struct fw_water_post_s {
    float presence;
    float water_fraction;
    float flood_score;
    int32_t is_flooded;
    int32_t conflict;
    int32_t early_exit_flag;
    int32_t wet_pixel_count;
    int32_t _pad;
} fw_water_post_t;

typedef struct fw_bbox_s {
    float x1;
    float y1;
    float x2;
    float y2;
    float conf;
    float water_contact;
    float box_water_ratio;
    float weight;
    int32_t cls_id;
    int32_t group_id;
    uint32_t flags;
    int32_t _pad;
} fw_bbox_t;

typedef struct fw_depth_estimate_s {
    float p10_cm;
    float p50_cm;
    float p90_cm;
    float spread_cm;
    int32_t level_id;
    int32_t n_evidence;
    int32_t n_dropped;
    int32_t valid;
    int32_t water_object_override;
    int32_t scene_object_conflict;
    float obj_p10_cm[12];
    float obj_p50_cm[12];
    float obj_p90_cm[12];
    float obj_weights[12];
    int32_t obj_kept[12];
    uint32_t obj_flags[12];
} fw_depth_estimate_t;

typedef struct fw_flood_result_s {
    fw_quality_stats_t quality;
    fw_water_post_t water;
    fw_depth_estimate_t depth;
    fw_bbox_t boxes[12];
    int32_t num_boxes;
    int32_t is_flooded;
    int32_t abstained;
    int32_t abstain_reason;
    int32_t early_exit;
    int32_t level_id;
    int32_t display_level_id;
    float estimate_cm;
    float smoothed_cm;
    int32_t has_depth;
    float total_ms;
    float graph_a_ms;
    float graph_b_ms;
} fw_flood_result_t;

typedef struct fw_engine_options_s {
    const char* models_dir;
    const char* trt_lib_dir;
    int32_t device_id;
    int32_t enable_early_exit;
    int32_t enable_temporal;
    int32_t enable_cuda_graphs;
    int32_t max_frame_width;
    int32_t max_frame_height;
} fw_engine_options_t;

// Library version
FW_API const char* fw_version(void);

// Standalone DeviceArena C API
FW_API fw_arena_t* fw_arena_create(int32_t max_w, int32_t max_h, int32_t device_id);
FW_API void fw_arena_destroy(fw_arena_t* arena);
FW_API size_t fw_arena_device_bytes(const fw_arena_t* arena);
FW_API int32_t fw_arena_malloc_count(const fw_arena_t* arena);

// Kernel C ABI entrypoints (host buffers -> GPU arena -> host output, for parity & external C callers)
FW_API int32_t fw_quality_gate(
    fw_arena_t* arena,
    const fw_frame_view_t* frame,
    fw_quality_stats_t* out_stats
);

FW_API int32_t fw_preprocess_wp(
    fw_arena_t* arena,
    const fw_frame_view_t* frame,
    int32_t out_fp16,
    void* out_nchw_host
);

FW_API int32_t fw_water_post(
    fw_arena_t* arena,
    const float* water_logits_host,
    int32_t height,
    int32_t width,
    float presence_logit,
    uint8_t* out_mask_host,
    fw_water_post_t* out_post
);

FW_API int32_t fw_preprocess_det(
    fw_arena_t* arena,
    const fw_frame_view_t* frame,
    int32_t out_fp16,
    void* out_nchw_host
);

FW_API int32_t fw_yolo_decode_nms(
    fw_arena_t* arena,
    const float* raw_output_host,
    int32_t num_classes,
    int32_t num_anchors,
    int32_t frame_w,
    int32_t frame_h,
    float conf_thr,
    float nms_iou,
    fw_bbox_t* out_boxes,
    int32_t* out_num_boxes
);

FW_API int32_t fw_roi_rgbm_geom(
    fw_arena_t* arena,
    const fw_frame_view_t* frame,
    const uint8_t* water_mask_host,
    int32_t mask_w,
    int32_t mask_h,
    const fw_bbox_t* boxes,
    int32_t num_boxes,
    int32_t out_fp16,
    void* out_roi_host,
    float* out_geom_host
);

FW_API int32_t fw_depth_fusion(
    fw_arena_t* arena,
    const float* probs_or_logits_host,
    const fw_bbox_t* boxes,
    int32_t num_boxes,
    int32_t frame_w,
    int32_t frame_h,
    float water_fraction,
    int32_t is_flooded_in,
    int32_t input_is_logits,
    fw_depth_estimate_t* out_depth
);

// End-to-end FloodEngine C ABI
FW_API fw_engine_t* fw_engine_create(const fw_engine_options_t* opts);
FW_API void fw_engine_destroy(fw_engine_t* engine);
FW_API int32_t fw_engine_process_frame(
    fw_engine_t* engine,
    const fw_frame_view_t* frame,
    double t_sec,
    fw_flood_result_t* out_result
);
FW_API void fw_engine_reset_temporal(fw_engine_t* engine);

#ifdef __cplusplus
}
#endif
