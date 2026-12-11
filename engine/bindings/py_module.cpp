#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "floodwatch/c_api.h"
#include "floodwatch/device_arena.hpp"
#include "floodwatch/flood_engine.hpp"
#include "floodwatch/kernels.hpp"
#include "floodwatch/types.hpp"

namespace nb = nanobind;
using namespace floodwatch;

namespace {

inline void check_cuda_nb(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

template <typename T>
nb::ndarray<nb::numpy, T> make_owned_ndarray(T* data, std::initializer_list<size_t> shape) {
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.begin(), owner);
}

// Half-precision numpy array (dtype=float16 via dlpack kFloat, 16 bits)
nb::ndarray<nb::numpy> make_owned_fp16_ndarray(uint16_t* data, std::initializer_list<size_t> shape) {
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<uint16_t*>(p); });
    const nb::dlpack::dtype f16_dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Float), 16, 1};
    return nb::ndarray<nb::numpy>(
        static_cast<void*>(data),
        shape.size(),
        shape.begin(),
        owner,
        nullptr,
        f16_dtype
    );
}

void upload_frame(
    DeviceArena& arena,
    const nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu>& img,
    bool is_bgr,
    int32_t mask_w = kWpWidth,
    int32_t mask_h = kWpHeight
) {
    if (img.ndim() != 3 || (img.shape(2) != 3 && img.shape(2) != 4)) {
        throw std::invalid_argument("Expected HWC uint8 image with 3 or 4 channels");
    }
    const int32_t H = static_cast<int32_t>(img.shape(0));
    const int32_t W = static_cast<int32_t>(img.shape(1));
    const int32_t C = static_cast<int32_t>(img.shape(2));
    const int32_t pitch = W * C;
    const size_t nbytes = static_cast<size_t>(pitch) * static_cast<size_t>(H);
    if (nbytes > arena.max_frame_bytes()) {
        throw std::invalid_argument("Frame exceeds DeviceArena max_frame_bytes");
    }

    *arena.h_frame_params = make_frame_params(W, H, C, pitch, is_bgr ? 1 : 0);
    arena.h_frame_params->mask_width = mask_w;
    arena.h_frame_params->mask_height = mask_h;
    check_cuda_nb(cudaMemcpy(arena.d_frame_in, img.data(), nbytes, cudaMemcpyHostToDevice), "H2D(frame)");
    check_cuda_nb(
        cudaMemcpy(arena.d_frame_params, arena.h_frame_params, sizeof(FrameParams), cudaMemcpyHostToDevice),
        "H2D(frame_params)"
    );
}

nb::dict run_quality_gate(
    DeviceArena& arena,
    nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> img,
    bool is_bgr
) {
    upload_frame(arena, img, is_bgr);
    QualityConfig qcfg{};
    kernels::launch_quality_gate(
        arena.d_frame_in, arena.d_frame_params, arena.d_quality_acc, arena.d_quality_out, qcfg, nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");
    check_cuda_nb(
        cudaMemcpy(arena.h_quality_out, arena.d_quality_out, sizeof(QualityStats), cudaMemcpyDeviceToHost),
        "D2H(quality_out)"
    );

    const QualityStats& st = *arena.h_quality_out;
    nb::dict d;
    d["brightness_mean"] = st.brightness_mean;
    d["brightness_var"] = st.brightness_var;
    d["contrast_std"] = st.contrast_std;
    d["laplacian_var"] = st.laplacian_var;
    d["dark_fraction"] = st.dark_fraction;
    d["edge_density"] = st.edge_density;
    d["flags"] = st.flags;
    d["hard_reject"] = (st.hard_reject != 0);
    d["is_night"] = (st.is_night != 0);
    return d;
}

nb::object run_preprocess_wp(
    DeviceArena& arena,
    nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> img,
    bool is_bgr,
    bool out_fp16
) {
    upload_frame(arena, img, is_bgr);
    kernels::launch_preprocess_wp(
        arena.d_frame_in, arena.d_frame_params, arena.d_wp_in, arena.d_wp_in_fp16, out_fp16, nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");

    const size_t elems = 3ull * kWpHeight * kWpWidth;
    if (out_fp16) {
        auto* buf = new uint16_t[elems];
        check_cuda_nb(
            cudaMemcpy(buf, arena.d_wp_in_fp16, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            "D2H(wp_in_fp16)"
        );
        return nb::cast(make_owned_fp16_ndarray(buf, {1, 3, static_cast<size_t>(kWpHeight), static_cast<size_t>(kWpWidth)}));
    }
    auto* buf = new float[elems];
    check_cuda_nb(cudaMemcpy(buf, arena.d_wp_in, elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H(wp_in)");
    return nb::cast(make_owned_ndarray(buf, {1, 3, static_cast<size_t>(kWpHeight), static_cast<size_t>(kWpWidth)}));
}

nb::dict run_water_post(
    DeviceArena& arena,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> water_logits,
    float presence_logit,
    bool early_exit_enabled
) {
    if (water_logits.ndim() != 2) {
        throw std::invalid_argument("expects 2D float32 water_logits (H, W)");
    }
    const int32_t H = static_cast<int32_t>(water_logits.shape(0));
    const int32_t W = static_cast<int32_t>(water_logits.shape(1));
    const size_t total = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (total > static_cast<size_t>(kWpHeight) * kWpWidth) {
        throw std::invalid_argument("water_logits exceeds 384x384 arena buffer");
    }

    check_cuda_nb(
        cudaMemcpy(arena.d_wp_water_logits, water_logits.data(), total * sizeof(float), cudaMemcpyHostToDevice),
        "H2D(water_logits)"
    );
    check_cuda_nb(
        cudaMemcpy(arena.d_wp_pres_logit, &presence_logit, sizeof(float), cudaMemcpyHostToDevice),
        "H2D(pres_logit)"
    );

    FloodRuleConfig rule{};
    rule.early_exit_enabled = early_exit_enabled ? 1 : 0;
    kernels::launch_water_post(
        arena.d_wp_water_logits, arena.d_wp_pres_logit, H, W,
        arena.d_water_mask, arena.d_water_count, arena.d_water_post_out, rule, nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");

    auto* mask_buf = new uint8_t[total];
    check_cuda_nb(cudaMemcpy(mask_buf, arena.d_water_mask, total, cudaMemcpyDeviceToHost), "D2H(water_mask)");
    check_cuda_nb(
        cudaMemcpy(arena.h_water_post_out, arena.d_water_post_out, sizeof(WaterPostOut), cudaMemcpyDeviceToHost),
        "D2H(water_post)"
    );

    const WaterPostOut& wp = *arena.h_water_post_out;
    nb::dict d;
    d["presence"] = wp.presence;
    d["water_fraction"] = wp.water_fraction;
    d["flood_score"] = wp.flood_score;
    d["is_flooded"] = (wp.is_flooded != 0);
    d["conflict"] = (wp.conflict != 0);
    d["early_exit_flag"] = (wp.early_exit_flag != 0);
    d["wet_pixel_count"] = wp.wet_pixel_count;
    d["water_mask"] = make_owned_ndarray(mask_buf, {static_cast<size_t>(H), static_cast<size_t>(W)});
    return d;
}

nb::object run_preprocess_det(
    DeviceArena& arena,
    nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> img,
    bool is_bgr,
    bool out_fp16
) {
    upload_frame(arena, img, is_bgr);
    kernels::launch_preprocess_det(
        arena.d_frame_in, arena.d_frame_params, arena.d_det_in, arena.d_det_in_fp16, out_fp16, nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");

    const size_t elems = 3ull * kDetHeight * kDetWidth;
    if (out_fp16) {
        auto* buf = new uint16_t[elems];
        check_cuda_nb(
            cudaMemcpy(buf, arena.d_det_in_fp16, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            "D2H(det_in_fp16)"
        );
        return nb::cast(make_owned_fp16_ndarray(buf, {1, 3, static_cast<size_t>(kDetHeight), static_cast<size_t>(kDetWidth)}));
    }
    auto* buf = new float[elems];
    check_cuda_nb(cudaMemcpy(buf, arena.d_det_in, elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H(det_in)");
    return nb::cast(make_owned_ndarray(buf, {1, 3, static_cast<size_t>(kDetHeight), static_cast<size_t>(kDetWidth)}));
}

nb::list run_yolo_decode_nms(
    DeviceArena& arena,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> raw_out,
    int32_t frame_w,
    int32_t frame_h,
    float conf_thr,
    float nms_iou,
    float dedupe_iou,
    float min_box_w,
    float min_box_h,
    int32_t max_objects
) {
    if (raw_out.ndim() != 3 || raw_out.shape(0) != 1) {
        throw std::invalid_argument("expects raw_out shape (1, 4+C, A)");
    }
    const int32_t channels = static_cast<int32_t>(raw_out.shape(1));
    const int32_t num_anchors = static_cast<int32_t>(raw_out.shape(2));
    const int32_t num_classes = channels - 4;
    if (num_classes <= 0 || num_classes > kDetNumClasses || num_anchors > kDetAnchors) {
        throw std::invalid_argument("raw_out dimensions exceed arena limits");
    }

    const size_t elems = static_cast<size_t>(channels) * static_cast<size_t>(num_anchors);
    check_cuda_nb(
        cudaMemcpy(arena.d_det_raw_out, raw_out.data(), elems * sizeof(float), cudaMemcpyHostToDevice),
        "H2D(det_raw_out)"
    );
    *arena.h_frame_params = make_frame_params(frame_w, frame_h, 3, frame_w * 3, 0);
    check_cuda_nb(
        cudaMemcpy(arena.d_frame_params, arena.h_frame_params, sizeof(FrameParams), cudaMemcpyHostToDevice),
        "H2D(frame_params)"
    );

    DetectorConfig dcfg{};
    dcfg.conf_threshold = conf_thr;
    dcfg.nms_iou = nms_iou;
    dcfg.dedupe_iou = dedupe_iou;
    dcfg.min_box_width_px = min_box_w;
    dcfg.min_box_height_px = min_box_h;
    dcfg.max_objects = max_objects;
    ObjectTableConst table{};

    kernels::launch_yolo_decode_nms(
        arena.d_det_raw_out, num_classes, num_anchors, arena.d_frame_params,
        arena.d_det_candidates, arena.d_det_cand_count, arena.d_boxes, arena.d_num_boxes, arena.d_groups,
        dcfg, table, nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");

    int32_t n_out = 0;
    check_cuda_nb(cudaMemcpy(&n_out, arena.d_num_boxes, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H(num_boxes)");
    std::vector<BBox> boxes(n_out);
    if (n_out > 0) {
        check_cuda_nb(
            cudaMemcpy(boxes.data(), arena.d_boxes, static_cast<size_t>(n_out) * sizeof(BBox), cudaMemcpyDeviceToHost),
            "D2H(boxes)"
        );
    }

    nb::list out;
    for (int i = 0; i < n_out; ++i) {
        nb::dict item;
        item["x1"] = boxes[i].x1;
        item["y1"] = boxes[i].y1;
        item["x2"] = boxes[i].x2;
        item["y2"] = boxes[i].y2;
        item["conf"] = boxes[i].conf;
        item["cls_id"] = boxes[i].cls_id;
        item["group_id"] = boxes[i].group_id;
        item["weight"] = boxes[i].weight;
        out.append(item);
    }
    return out;
}

nb::dict run_roi_rgbm_geom(
    DeviceArena& arena,
    nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> img,
    nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> water_mask,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> boxes_xyxy,
    bool is_bgr,
    bool out_fp16,
    bool use_bicubic
) {
    if (water_mask.ndim() != 2) {
        throw std::invalid_argument("expects 2D uint8 water_mask");
    }
    if (boxes_xyxy.ndim() != 2 || boxes_xyxy.shape(1) < 4) {
        throw std::invalid_argument("expects boxes shape (N, 4+)");
    }
    const int32_t N = static_cast<int32_t>(boxes_xyxy.shape(0));
    if (N < 0 || N > kMaxObjects) {
        throw std::invalid_argument("expects 0 <= N <= 12");
    }
    const int32_t mh = static_cast<int32_t>(water_mask.shape(0));
    const int32_t mw = static_cast<int32_t>(water_mask.shape(1));
    if (static_cast<size_t>(mh) * mw > static_cast<size_t>(kWpHeight) * kWpWidth) {
        throw std::invalid_argument("water_mask exceeds 384x384 arena buffer");
    }

    upload_frame(arena, img, is_bgr, mw, mh);
    check_cuda_nb(
        cudaMemcpy(arena.d_water_mask, water_mask.data(), static_cast<size_t>(mh) * mw, cudaMemcpyHostToDevice),
        "H2D(water_mask)"
    );

    if (N > 0) {
        std::vector<BBox> h_boxes(N);
        const size_t stride = boxes_xyxy.shape(1);
        const float* bp = boxes_xyxy.data();
        for (int i = 0; i < N; ++i) {
            h_boxes[i].x1 = bp[i * stride + 0];
            h_boxes[i].y1 = bp[i * stride + 1];
            h_boxes[i].x2 = bp[i * stride + 2];
            h_boxes[i].y2 = bp[i * stride + 3];
            h_boxes[i].conf = (stride >= 5) ? bp[i * stride + 4] : 1.0f;
        }
        check_cuda_nb(
            cudaMemcpy(arena.d_boxes, h_boxes.data(), static_cast<size_t>(N) * sizeof(BBox), cudaMemcpyHostToDevice),
            "H2D(boxes)"
        );
    }
    check_cuda_nb(cudaMemcpy(arena.d_num_boxes, &N, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D(num_boxes)");

    RoiGeomConfig rcfg{};
    rcfg.out_fp16 = out_fp16 ? 1 : 0;
    rcfg.use_bicubic = use_bicubic ? 1 : 0;
    if (N > 0) {
        kernels::launch_roi_rgbm_geom(
            arena.d_frame_in, arena.d_water_mask, arena.d_frame_params,
            arena.d_boxes, arena.d_num_boxes, N,
            arena.d_roi_rgbm, arena.d_roi_rgbm_fp16, arena.d_geom, rcfg, nullptr
        );
        check_cuda_nb(cudaGetLastError(), "launch");
    }

    const size_t roi_elems = static_cast<size_t>(N) * 4ull * kRoiSize * kRoiSize;
    const size_t geom_elems = static_cast<size_t>(N) * kGeomDim;
    auto* geom_buf = new float[geom_elems > 0 ? geom_elems : 1];
    if (N > 0) {
        check_cuda_nb(
            cudaMemcpy(geom_buf, arena.d_geom, geom_elems * sizeof(float), cudaMemcpyDeviceToHost),
            "D2H(geom)"
        );
    }

    nb::dict d;
    if (out_fp16) {
        auto* roi_buf = new uint16_t[roi_elems > 0 ? roi_elems : 1];
        if (N > 0) {
            check_cuda_nb(
                cudaMemcpy(roi_buf, arena.d_roi_rgbm_fp16, roi_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                "D2H(roi_fp16)"
            );
        }
        d["roi_rgbm"] = make_owned_fp16_ndarray(
            roi_buf, {static_cast<size_t>(N), 4, static_cast<size_t>(kRoiSize), static_cast<size_t>(kRoiSize)}
        );
    } else {
        auto* roi_buf = new float[roi_elems > 0 ? roi_elems : 1];
        if (N > 0) {
            check_cuda_nb(
                cudaMemcpy(roi_buf, arena.d_roi_rgbm, roi_elems * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H(roi_fp32)"
            );
        }
        d["roi_rgbm"] = make_owned_ndarray(
            roi_buf, {static_cast<size_t>(N), 4, static_cast<size_t>(kRoiSize), static_cast<size_t>(kRoiSize)}
        );
    }
    d["geom"] = make_owned_ndarray(geom_buf, {static_cast<size_t>(N), static_cast<size_t>(kGeomDim)});
    return d;
}

nb::dict run_depth_fusion(
    DeviceArena& arena,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> probs_or_logits,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> boxes_xyxy_conf_wc,
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> group_ids,
    int32_t frame_w,
    int32_t frame_h,
    float water_fraction,
    bool is_flooded_in,
    bool input_is_logits
) {
    const int32_t N = static_cast<int32_t>(group_ids.shape(0));
    if (N < 0 || N > kMaxObjects) {
        throw std::invalid_argument("expects 0 <= N <= 12 objects");
    }
    if (N > 0) {
        if (probs_or_logits.ndim() != 2 || probs_or_logits.shape(0) != static_cast<size_t>(N) ||
            probs_or_logits.shape(1) != static_cast<size_t>(kNumBins)) {
            throw std::invalid_argument("probs_or_logits must have shape (N, 19)");
        }
        if (boxes_xyxy_conf_wc.ndim() != 2 || boxes_xyxy_conf_wc.shape(0) != static_cast<size_t>(N) ||
            boxes_xyxy_conf_wc.shape(1) < 5) {
            throw std::invalid_argument("boxes must have shape (N, 5 or 6): [x1, y1, x2, y2, conf, (water_contact)]");
        }
        std::vector<BBox> h_boxes(N);
        const bool has_wc = (boxes_xyxy_conf_wc.shape(1) >= 6);
        const size_t stride = boxes_xyxy_conf_wc.shape(1);
        const float* bptr = boxes_xyxy_conf_wc.data();
        const int32_t* gptr = group_ids.data();
        for (int i = 0; i < N; ++i) {
            h_boxes[i].x1 = bptr[i * stride + 0];
            h_boxes[i].y1 = bptr[i * stride + 1];
            h_boxes[i].x2 = bptr[i * stride + 2];
            h_boxes[i].y2 = bptr[i * stride + 3];
            h_boxes[i].conf = bptr[i * stride + 4];
            h_boxes[i].water_contact = has_wc ? bptr[i * stride + 5] : -1.0f;
            h_boxes[i].group_id = gptr[i];
            h_boxes[i].cls_id = gptr[i];
        }
        check_cuda_nb(
            cudaMemcpy(
                arena.d_probs,
                probs_or_logits.data(),
                static_cast<size_t>(N) * kNumBins * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            "H2D(probs)"
        );
        check_cuda_nb(
            cudaMemcpy(arena.d_boxes, h_boxes.data(), static_cast<size_t>(N) * sizeof(BBox), cudaMemcpyHostToDevice),
            "H2D(boxes)"
        );
    }

    DepthFusionConfig cfg{};
    cfg.input_is_logits = input_is_logits ? 1 : 0;
    ObjectTableConst table{};

    kernels::launch_depth_fusion_standalone(
        arena.d_probs,
        arena.d_boxes,
        N,
        frame_w,
        frame_h,
        water_fraction,
        is_flooded_in ? 1 : 0,
        arena.d_cdf_basis,
        arena.d_cdf_basis_large,
        arena.d_depth_out,
        cfg,
        table,
        nullptr
    );
    check_cuda_nb(cudaGetLastError(), "launch");
    check_cuda_nb(
        cudaMemcpy(arena.h_depth_out, arena.d_depth_out, sizeof(DepthEstimate), cudaMemcpyDeviceToHost),
        "D2H(depth_out)"
    );

    const DepthEstimate& out = *arena.h_depth_out;
    std::vector<float> obj_p10(out.obj_p10_cm, out.obj_p10_cm + N);
    std::vector<float> obj_p50(out.obj_p50_cm, out.obj_p50_cm + N);
    std::vector<float> obj_p90(out.obj_p90_cm, out.obj_p90_cm + N);
    std::vector<float> obj_w(out.obj_weights, out.obj_weights + N);
    std::vector<int32_t> obj_kept(out.obj_kept, out.obj_kept + N);
    std::vector<uint32_t> obj_flags(out.obj_flags, out.obj_flags + N);

    nb::dict d;
    d["p10_cm"] = out.p10_cm;
    d["p50_cm"] = out.p50_cm;
    d["p90_cm"] = out.p90_cm;
    d["spread_cm"] = out.spread_cm;
    d["level_id"] = out.level_id;
    d["n_evidence"] = out.n_evidence;
    d["n_dropped"] = out.n_dropped;
    d["valid"] = (out.valid != 0);
    d["water_object_override"] = (out.water_object_override != 0);
    d["scene_object_conflict"] = (out.scene_object_conflict != 0);
    d["obj_p10_cm"] = obj_p10;
    d["obj_p50_cm"] = obj_p50;
    d["obj_p90_cm"] = obj_p90;
    d["obj_weights"] = obj_w;
    d["obj_kept"] = obj_kept;
    d["obj_flags"] = obj_flags;
    return d;
}

}  // namespace

NB_MODULE(_floodwatch_engine, m) {
    m.doc() = "FloodWatch Phase 4 C++20 + CUDA + TensorRT 10 Edge Inference Engine";

    m.def("version", []() { return std::string(fw_version()); });

    nb::class_<DeviceArena>(m, "DeviceArena")
        .def("__init__", [](DeviceArena* self, int32_t max_w, int32_t max_h, int32_t device_id) {
            ArenaConfig cfg{};
            cfg.max_frame_width = max_w;
            cfg.max_frame_height = max_h;
            cfg.device_id = device_id;
            new (self) DeviceArena(cfg);
        }, nb::arg("max_w") = 3840, nb::arg("max_h") = 2160, nb::arg("device_id") = 0)
        .def_prop_ro("device_bytes", &DeviceArena::device_bytes)
        .def_prop_ro("host_pinned_bytes", &DeviceArena::host_pinned_bytes)
        .def_prop_ro("max_frame_bytes", &DeviceArena::max_frame_bytes)
        .def_prop_ro("malloc_count", &DeviceArena::malloc_count)
        .def_prop_ro("device_id", &DeviceArena::device_id);

    m.def("quality_gate", &run_quality_gate,
          nb::arg("arena"), nb::arg("image"), nb::arg("is_bgr") = true);

    m.def("preprocess_wp", &run_preprocess_wp,
          nb::arg("arena"), nb::arg("image"), nb::arg("is_bgr") = true, nb::arg("out_fp16") = false);

    m.def("water_post", &run_water_post,
          nb::arg("arena"), nb::arg("water_logits"), nb::arg("presence_logit"), nb::arg("early_exit_enabled") = true);

    m.def("preprocess_det", &run_preprocess_det,
          nb::arg("arena"), nb::arg("image"), nb::arg("is_bgr") = true, nb::arg("out_fp16") = false);

    m.def("yolo_decode_nms", &run_yolo_decode_nms,
          nb::arg("arena"), nb::arg("raw_out"), nb::arg("frame_w"), nb::arg("frame_h"),
          nb::arg("conf_thr") = 0.25f, nb::arg("nms_iou") = 0.45f, nb::arg("dedupe_iou") = 0.55f,
          nb::arg("min_box_w") = 0.0f, nb::arg("min_box_h") = 0.0f, nb::arg("max_objects") = 12);

    m.def("roi_rgbm_geom", &run_roi_rgbm_geom,
          nb::arg("arena"), nb::arg("image"), nb::arg("water_mask"), nb::arg("boxes"),
          nb::arg("is_bgr") = true, nb::arg("out_fp16") = false, nb::arg("use_bicubic") = true);

    m.def("depth_fusion", &run_depth_fusion,
          nb::arg("arena"), nb::arg("probs_or_logits"), nb::arg("boxes"), nb::arg("group_ids"),
          nb::arg("frame_w"), nb::arg("frame_h"), nb::arg("water_fraction") = -1.0f,
          nb::arg("is_flooded_in") = true, nb::arg("input_is_logits") = false);

    nb::class_<FloodEngine>(m, "FloodEngine")
        .def("__init__", [](
            FloodEngine* self,
            const std::string& models_dir,
            const std::string& trt_lib_dir,
            int32_t device_id,
            bool enable_early_exit,
            bool enable_cuda_graphs,
            bool enable_temporal,
            int32_t max_w,
            int32_t max_h
        ) {
            EngineConfig cfg{};
            cfg.models_dir = models_dir;
            cfg.trt_lib_dir = trt_lib_dir;
            cfg.device_id = device_id;
            cfg.enable_early_exit = enable_early_exit;
            cfg.enable_cuda_graphs = enable_cuda_graphs;
            cfg.enable_temporal = enable_temporal;
            cfg.max_frame_width = max_w;
            cfg.max_frame_height = max_h;
            new (self) FloodEngine(cfg);
        },
        nb::arg("models_dir") = "models/v21_edge",
        nb::arg("trt_lib_dir") = "",
        nb::arg("device_id") = 0,
        nb::arg("enable_early_exit") = true,
        nb::arg("enable_cuda_graphs") = true,
        nb::arg("enable_temporal") = false,
        nb::arg("max_w") = 3840,
        nb::arg("max_h") = 2160)
        .def_prop_ro("cuda_graphs_active", &FloodEngine::cuda_graphs_active)
        .def_prop_ro("trt_version", &FloodEngine::trt_version)
        .def_prop_ro("arena_device_bytes", [](const FloodEngine& e) { return e.arena().device_bytes(); })
        .def_prop_ro("arena_malloc_count", [](const FloodEngine& e) { return e.arena().malloc_count(); })
        .def("reset_temporal", &FloodEngine::reset_temporal)
        .def("process_frame", [](
            FloodEngine& self,
            nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> img,
            bool is_bgr,
            double t_sec
        ) {
            if (img.ndim() != 3 || (img.shape(2) != 3 && img.shape(2) != 4)) {
                throw std::invalid_argument("FloodEngine.process_frame expects HWC uint8 image (3 or 4 channels)");
            }
            FrameView fv{};
            fv.data = img.data();
            fv.height = static_cast<int32_t>(img.shape(0));
            fv.width = static_cast<int32_t>(img.shape(1));
            fv.channels = static_cast<int32_t>(img.shape(2));
            fv.pitch = fv.width * fv.channels;
            fv.is_bgr = is_bgr ? 1 : 0;

            const FloodResult r = self.process_frame(fv, t_sec);
            static constexpr const char* kLevelNames[kNumLevels] = {"b0", "b1", "b2", "b3", "b4"};

            nb::dict out;
            out["is_flooded"] = (r.is_flooded != 0);
            out["abstained"] = (r.abstained != 0);
            out["abstain_reason"] = r.abstain_reason;
            out["early_exit"] = (r.early_exit != 0);
            out["level_id"] = r.level_id;
            out["level_name"] = std::string(kLevelNames[r.level_id >= 0 && r.level_id < kNumLevels ? r.level_id : 0]);
            out["display_level_id"] = r.display_level_id;
            out["display_level_name"] = std::string(kLevelNames[r.display_level_id >= 0 && r.display_level_id < kNumLevels ? r.display_level_id : 0]);
            out["has_depth"] = (r.has_depth != 0);
            out["estimate_cm"] = r.estimate_cm;
            out["smoothed_cm"] = r.smoothed_cm;
            out["p10_cm"] = r.depth.p10_cm;
            out["p50_cm"] = r.depth.p50_cm;
            out["p90_cm"] = r.depth.p90_cm;
            out["spread_cm"] = r.depth.spread_cm;
            out["n_evidence"] = r.depth.n_evidence;
            out["n_dropped"] = r.depth.n_dropped;
            out["num_boxes"] = r.num_boxes;
            out["presence"] = r.water.presence;
            out["water_fraction"] = r.water.water_fraction;
            out["flood_score"] = r.water.flood_score;
            out["conflict"] = (r.water.conflict != 0);
            out["quality_hard_reject"] = (r.quality.hard_reject != 0);
            out["brightness_mean"] = r.quality.brightness_mean;
            out["laplacian_var"] = r.quality.laplacian_var;
            out["total_ms"] = r.total_ms;
            out["graph_a_ms"] = r.graph_a_ms;
            out["graph_b_ms"] = r.graph_b_ms;
            return out;
        }, nb::arg("image"), nb::arg("is_bgr") = false, nb::arg("t_sec") = 0.0);
}
