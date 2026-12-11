#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace floodwatch {

// Compile-time architectural constants matching v21_edge & configs/*.json
inline constexpr int32_t kMaxObjects = 12;
inline constexpr int32_t kMaxDetCandidates = 512;
inline constexpr int32_t kNumBins = 19;
inline constexpr int32_t kCdfGridSize = 256;
inline constexpr int32_t kNumGroups = 4;  // 0:person, 1:car, 2:large, 3:twowheel
inline constexpr int32_t kNumLevels = 5;  // b0..b4
inline constexpr int32_t kWpHeight = 384;
inline constexpr int32_t kWpWidth = 384;
inline constexpr int32_t kDetHeight = 512;
inline constexpr int32_t kDetWidth = 512;
inline constexpr int32_t kDetAnchors = 5376;
inline constexpr int32_t kDetNumClasses = 6;  // person, bicycle, motorcycle, car, bus, truck
inline constexpr int32_t kRoiSize = 224;
inline constexpr int32_t kGeomDim = 5;
inline constexpr float kDefaultCdfMaxCm = 250.0f;
inline constexpr float kLargeCdfMaxCm = 435.0f;

// Quality flag bitmask
enum QualityFlags : uint32_t {
    kQFlagNone = 0u,
    kQFlagBlur = 1u << 0,
    kQFlagDark = 1u << 1,
    kQFlagOverexposed = 1u << 2,
    kQFlagLowContrast = 1u << 3,
    kQFlagNoTexture = 1u << 4,
    kQFlagPossibleOcclusion = 1u << 5,
    kQFlagDecodeFailed = 1u << 6,
};

// Box flag bitmask
enum BoxFlags : uint32_t {
    kBoxFlagNone = 0u,
    kBoxFlagIsRider = 1u << 0,
    kBoxFlagDroppedTruncated = 1u << 1,
    kBoxFlagDroppedWideInterval = 1u << 2,
    kBoxFlagDroppedDryBase = 1u << 3,
};

// Non-owning view over a host or device image buffer (HWC uint8)
struct FrameView {
    const uint8_t* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    int32_t channels = 3;
    int32_t pitch = 0;     // row stride in bytes (0 => width * channels)
    int32_t is_bgr = 0;    // 1 = BGR (OpenCV), 0 = RGB (PIL)
};

// Device-resident per-frame descriptor updated via 32-byte H2D copy before CUDA Graph launch
struct alignas(16) FrameParams {
    int32_t width = 0;
    int32_t height = 0;
    int32_t pitch = 0;
    int32_t channels = 3;
    int32_t is_bgr = 0;
    // Letterbox parameters for (computed on host when FrameParams is filled)
    float det_scale = 1.0f;
    int32_t det_nw = kDetWidth;
    int32_t det_nh = kDetHeight;
    int32_t det_pad_left = 0;
    int32_t det_pad_top = 0;
    int32_t mask_width = kWpWidth;
    int32_t mask_height = kWpHeight;
};

struct QualityConfig {
    float blur_threshold = 30.0f;
    float dark_threshold = 40.0f;
    float bright_threshold = 220.0f;
    float contrast_threshold = 15.0f;
    float no_texture_threshold = 0.002f;
    float occlusion_std_max = 3.0f;
    float occlusion_edge_max = 0.0005f;
    float occlusion_mean_min = 40.0f;
    float occlusion_mean_max = 250.0f;
    float edge_grad_threshold = 100.0f;
};

struct alignas(16) QualityStats {
    float brightness_mean = 0.0f;
    float brightness_var = 0.0f;
    float contrast_std = 0.0f;
    float laplacian_var = 0.0f;
    float dark_fraction = 0.0f;
    float edge_density = 0.0f;
    uint32_t flags = kQFlagNone;
    int32_t hard_reject = 0;
    int32_t is_night = 0;
    int32_t _pad = 0;
};

struct FloodRuleConfig {
    float coef_logit_presence = 0.50159006f;
    float coef_water_fraction = 4.14589687f;
    float bias = 3.628953448042001f;
    float threshold = 0.36756172977629736f;
    float min_water_confirm = 0.002f;
    float water_override_threshold = 0.04f;
    float water_override_contact_min = 0.15f;
    int32_t early_exit_enabled = 1;
    float early_exit_max_wf = 0.001f;
    float early_exit_max_presence = 0.05f;
};

struct alignas(16) WaterPostOut {
    float presence = 0.0f;
    float water_fraction = 0.0f;
    float flood_score = 0.0f;
    int32_t is_flooded = 0;
    int32_t conflict = 0;
    int32_t early_exit_flag = 0;
    int32_t wet_pixel_count = 0;
    int32_t _pad = 0;
};

struct alignas(16) BBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float conf = 0.0f;
    float water_contact = -1.0f;  // -1 => unknown / no mask
    float box_water_ratio = 0.5f;
    float weight = 0.0f;
    int32_t cls_id = -1;
    int32_t group_id = -1;
    uint32_t flags = kBoxFlagNone;
    int32_t _pad = 0;
};

struct DetectorConfig {
    float conf_threshold = 0.25f;
    float nms_iou = 0.45f;
    float dedupe_iou = 0.55f;
    float vehicle_containment_ratio = 0.70f;
    float vehicle_cross_class_iou = 0.60f;
    float min_box_width_px = 20.0f;
    float min_box_height_px = 40.0f;
    int32_t max_objects = kMaxObjects;
    float conf_power = 1.0f;
    float size_power = 0.5f;
    float group_trust[kNumGroups] = {1.0f, 1.0f, 0.15f, 1.0f};
};

struct RoiGeomConfig {
    float head_context = 0.35f;
    int32_t roi_size = kRoiSize;
    int32_t use_bicubic = 1;
    int32_t out_fp16 = 0;
};

// Constant physical priors and level thresholds matching configs/object_tables.json & levels.json
struct ObjectTableConst {
    float f_bin_edges[kNumBins + 1] = {
        0.0f,    0.0059f, 0.03f,   0.0588f, 0.09f,  0.125f, 0.1875f, 0.25f, 0.3125f, 0.375f,
        0.4375f, 0.5f,    0.5625f, 0.625f,  0.6875f, 0.75f,  0.8125f, 0.875f, 0.9375f, 1.0f,
    };
    float group_height_mean_cm[kNumGroups] = {168.0f, 150.0f, 300.0f, 105.0f};
    float group_height_sd_cm[kNumGroups] = {9.0f, 15.0f, 45.0f, 12.0f};
    float group_trust[kNumGroups] = {1.0f, 1.0f, 0.15f, 1.0f};
    float level_upper_edges_cm[kNumLevels - 1] = {0.0f, 10.0f, 42.5f, 85.0f};
    // Class ID (YOLO 6-class: 0:person, 1:bicycle, 2:motorcycle, 3:car, 4:bus, 5:truck) -> group_id
    int32_t cls_to_group[kDetNumClasses] = {0, 3, 3, 1, 2, 2};
};

struct DepthFusionConfig {
    float max_rel_width_80 = 0.62f;
    float truncation_margin_px = 2.0f;
    float water_contact_min = 0.05f;
    float min_mask_frac_for_contact = 0.06f;
    float rider_overlap_ratio = 0.30f;
    float conf_power = 1.0f;
    float size_power = 0.5f;
    int32_t sharpness_weight = 1;
    float sharpness_ref_cm = 45.0f;
    float sharpness_ref_rel = 0.35f;
    float rider_downweight = 0.15f;
    float nominal_coverage = 0.80f;
    float conflict_cm = 30.0f;
    float water_override_threshold = 0.04f;
    float water_override_contact_min = 0.15f;
    int32_t input_is_logits = 1;  // 1 => apply softmax inside depth_fusion; 0 => inputs already probs
};

struct alignas(16) DepthEstimate {
    float p10_cm = 0.0f;
    float p50_cm = 0.0f;
    float p90_cm = 0.0f;
    float spread_cm = 0.0f;
    int32_t level_id = 0;         // 0..4 => b0..b4
    int32_t n_evidence = 0;       // kept objects after C5 filter
    int32_t n_dropped = 0;        // dropped objects by C5 filter
    int32_t valid = 0;            // 1 if n_evidence > 0
    int32_t water_object_override = 0;
    int32_t scene_object_conflict = 0;
    float obj_p10_cm[kMaxObjects] = {};
    float obj_p50_cm[kMaxObjects] = {};
    float obj_p90_cm[kMaxObjects] = {};
    float obj_weights[kMaxObjects] = {};
    int32_t obj_kept[kMaxObjects] = {};
    uint32_t obj_flags[kMaxObjects] = {};
};

struct TemporalConfigCpp {
    int32_t enabled = 0;
    int32_t window_size = 5;
    float max_rate_cm_per_s = 2.0f;
    float hysteresis_cm = 1.5f;
    float max_gap_s = 30.0f;
    int32_t moving_camera = 0;
};

struct FloodResult {
    QualityStats quality;
    WaterPostOut water;
    DepthEstimate depth;
    BBox boxes[kMaxObjects];
    int32_t num_boxes = 0;
    int32_t is_flooded = 0;
    int32_t abstained = 0;
    int32_t abstain_reason = 0;   // 0=none, 1=quality_rejected, 2=no_reference_object
    int32_t early_exit = 0;
    int32_t level_id = 0;         // raw level 0..4 (b0..b4)
    int32_t display_level_id = 0; // after hysteresis
    float estimate_cm = 0.0f;
    float smoothed_cm = 0.0f;
    int32_t has_depth = 0;
    float total_ms = 0.0f;
    float graph_a_ms = 0.0f;
    float graph_b_ms = 0.0f;
};

// Host helper: exact analytical CDF basis M[K, G] = P(U_k * H <= z_j) via 8-pt Gauss-Legendre quadrature
// Mirrors src/floodwatch/models/depth_cdf.py::build_cdf_basis in double precision, cast to float32.
inline void build_cdf_basis_cpu(
    double h_mean,
    double h_sd,
    const float* edges,
    int32_t num_bins,
    double z_max,
    int32_t grid_size,
    float* out_basis
) {
    // 8-point Gauss-Legendre nodes and weights on [-1, 1]
    static constexpr double kNodes[8] = {
        -0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582, -0.18343464249564980494,
         0.18343464249564980494,  0.52553240991632898582,  0.79666647741362673959,  0.96028985649753623168,
    };
    static constexpr double kWeights[8] = {
        0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728734, 0.36268378337836198297,
        0.36268378337836198297, 0.31370664587788728734, 0.22238103445337447054, 0.10122853629037625915,
    };
    static constexpr double kInvSqrt2 = 0.70710678118654752440;

    const double mean = (h_mean > 1e-6) ? h_mean : 1e-6;
    const double sd = (h_sd > 0.0) ? h_sd : 0.0;
    const double h_lo = (mean - 3.0 * sd > 1e-6) ? (mean - 3.0 * sd) : 1e-6;
    const double h_hi = (mean + 3.0 * sd > h_lo) ? (mean + 3.0 * sd) : h_lo;
    const double resolved_max = (z_max > h_hi) ? z_max : h_hi;

    double phi_lo = 0.0, phi_hi = 1.0, denom = 1.0;
    if (sd > 0.0) {
        phi_lo = 0.5 * (1.0 + std::erf(((h_lo - mean) / sd) * kInvSqrt2));
        phi_hi = 0.5 * (1.0 + std::erf(((h_hi - mean) / sd) * kInvSqrt2));
        denom = (phi_hi - phi_lo > 1e-12) ? (phi_hi - phi_lo) : 1e-12;
    }

    auto trunc_cdf = [&](double x) -> double {
        if (sd <= 0.0) return (x >= mean) ? 1.0 : 0.0;
        if (x <= h_lo) return 0.0;
        if (x >= h_hi) return 1.0;
        const double z = (x - mean) / sd;
        const double phi = 0.5 * (1.0 + std::erf(z * kInvSqrt2));
        double val = (phi - phi_lo) / denom;
        if (val < 0.0) val = 0.0;
        if (val > 1.0) val = 1.0;
        return val;
    };

    const double dz = resolved_max / static_cast<double>(grid_size > 1 ? grid_size - 1 : 1);
    for (int32_t k = 0; k < num_bins; ++k) {
        const double a = static_cast<double>(edges[k]);
        const double b = static_cast<double>(edges[k + 1]);
        const double width = (b - a > 1e-12) ? (b - a) : 1e-12;
        double running_max = 0.0;
        for (int32_t j = 0; j < grid_size; ++j) {
            const double z = dz * static_cast<double>(j);
            double val = 0.0;
            if (j > 0 && z > 0.0) {
                const double f1 = z / h_hi;
                const double f2 = z / h_lo;
                const double min_b_f1 = (b < f1) ? b : f1;
                const double flat_one = (min_b_f1 - a > 0.0) ? (min_b_f1 - a) : 0.0;
                const double f_l = (a > f1) ? a : f1;
                const double f_r = (b < f2) ? b : f2;
                const double span = f_r - f_l;
                double active_int = 0.0;
                if (span > 1e-12 && sd > 0.0) {
                    const double mid = 0.5 * (f_l + f_r);
                    const double half = 0.5 * span;
                    double sum = 0.0;
                    for (int q = 0; q < 8; ++q) {
                        double fn = mid + half * kNodes[q];
                        if (fn < 1e-12) fn = 1e-12;
                        sum += kWeights[q] * trunc_cdf(z / fn);
                    }
                    active_int = half * sum;
                }
                val = (flat_one + active_int) / width;
                if (val < 0.0) val = 0.0;
                if (val > 1.0) val = 1.0;
            }
            if (val > running_max) running_max = val;
            out_basis[k * grid_size + j] = static_cast<float>(running_max);
        }
    }
}

inline FrameParams make_frame_params(
    int32_t width,
    int32_t height,
    int32_t channels,
    int32_t pitch,
    int32_t is_bgr
) {
    FrameParams p{};
    p.width = width;
    p.height = height;
    p.channels = channels;
    p.pitch = (pitch > 0) ? pitch : (width * channels);
    p.is_bgr = is_bgr;
    const float rw = static_cast<float>(kDetWidth) / static_cast<float>(width > 1 ? width : 1);
    const float rh = static_cast<float>(kDetHeight) / static_cast<float>(height > 1 ? height : 1);
    const float r = (rw < rh) ? rw : rh;
    const int32_t nw = static_cast<int32_t>(std::lround(static_cast<double>(width) * r));
    const int32_t nh = static_cast<int32_t>(std::lround(static_cast<double>(height) * r));
    const double dw = static_cast<double>(kDetWidth - nw) * 0.5;
    const double dh = static_cast<double>(kDetHeight - nh) * 0.5;
    p.det_scale = r;
    p.det_nw = nw;
    p.det_nh = nh;
    p.det_pad_left = static_cast<int32_t>(std::lround(dw - 0.1));
    p.det_pad_top = static_cast<int32_t>(std::lround(dh - 0.1));
    p.mask_width = kWpWidth;
    p.mask_height = kWpHeight;
    return p;
}

}  // namespace floodwatch
