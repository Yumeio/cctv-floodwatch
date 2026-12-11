#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "floodwatch/types.hpp"

namespace floodwatch::kernels {

// 1-pass tile quality gate (brightness_mean, brightness_var, laplacian_var,
// dark_fraction, edge_density)
void launch_quality_gate(const uint8_t *d_frame, const FrameParams *d_params,
                         double *d_acc, QualityStats *d_out,
                         const QualityConfig &cfg, cudaStream_t stream);

// Fused BGR/RGB -> bilinear resize 384x384 -> ImageNet norm -> NCHW (FP32 or
// FP16 half2)
void launch_preprocess_wp(const uint8_t *d_frame, const FrameParams *d_params,
                          float *d_out_fp32, __half *d_out_fp16, bool out_fp16,
                          cudaStream_t stream);

// Fused sigmoid + binary mask + warp-reduce water_fraction + logistic
// flood_rule + early_exit_flag
void launch_water_post(const float *d_water_logits, const float *d_pres_logit,
                       int32_t mask_h, int32_t mask_w, uint8_t *d_water_mask,
                       uint32_t *d_wet_count, WaterPostOut *d_out,
                       const FloodRuleConfig &rule, cudaStream_t stream);

// Fused BGR/RGB -> letterbox 512x512 -> /255.0 -> NCHW (FP32 or FP16 half2)
void launch_preprocess_det(const uint8_t *d_frame, const FrameParams *d_params,
                           float *d_out_fp32, __half *d_out_fp16, bool out_fp16,
                           cudaStream_t stream);

// Fused YOLO decode (warp-ballot) + GPU NMS + dedupe +
// suppress_contained_vehicles + top-12 selection
void launch_yolo_decode_nms(const float *d_raw_out, int32_t num_classes,
                            int32_t num_anchors, const FrameParams *d_params,
                            BBox *d_candidates, uint32_t *d_cand_count,
                            BBox *d_boxes_out, int32_t *d_num_boxes_out,
                            int64_t *d_groups_out,
                            const DetectorConfig &det_cfg,
                            const ObjectTableConst &table, cudaStream_t stream);

// Batched dynamic-slot ROI RGBM (224x224) + 5D geometry (water_contact &
// box_water_ratio via warp reduce)
void launch_roi_rgbm_geom(const uint8_t *d_frame, const uint8_t *d_water_mask,
                          const FrameParams *d_params, BBox *d_boxes,
                          const int32_t *d_num_boxes, int32_t max_slots,
                          float *d_roi_fp32, __half *d_roi_fp16, float *d_geom,
                          const RoiGeomConfig &cfg, cudaStream_t stream);

// Analytical depth CDF fusion (shared-mem basis + C5 filter + rider mark + warp
// quantile inversion + b0-b4)
void launch_depth_fusion(const float *d_probs_or_logits, const BBox *d_boxes,
                         const int32_t *d_num_boxes,
                         const FrameParams *d_params,
                         const WaterPostOut *d_water_post,
                         const float *d_cdf_basis_250,
                         const float *d_cdf_basis_435, DepthEstimate *d_out,
                         const DepthFusionConfig &cfg,
                         const ObjectTableConst &table, cudaStream_t stream);

// standalone overload with explicit scalar water_fraction / is_flooded (for
// direct parity testing)
void launch_depth_fusion_standalone(
    const float *d_probs_or_logits, const BBox *d_boxes, int32_t num_boxes,
    int32_t frame_w, int32_t frame_h, float water_fraction,
    int32_t is_flooded_in, const float *d_cdf_basis_250,
    const float *d_cdf_basis_435, DepthEstimate *d_out,
    const DepthFusionConfig &cfg, const ObjectTableConst &table,
    cudaStream_t stream);

} // namespace floodwatch::kernels
