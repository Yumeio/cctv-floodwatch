#include "floodwatch/device_arena.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace floodwatch {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

}  // namespace

DeviceArena::DeviceArena(const ArenaConfig& cfg) : cfg_(cfg) {
    check_cuda(cudaSetDevice(cfg_.device_id), "cudaSetDevice");

    max_frame_bytes_ = static_cast<size_t>(cfg_.max_frame_width) *
                       static_cast<size_t>(cfg_.max_frame_height) *
                       static_cast<size_t>(cfg_.max_frame_channels);
    const size_t n_obj = static_cast<size_t>(cfg_.max_objects);
    const size_t n_cand = static_cast<size_t>(cfg_.max_det_candidates);

    const size_t wp_elems = 3ull * kWpHeight * kWpWidth;
    const size_t wp_mask_elems = static_cast<size_t>(kWpHeight) * kWpWidth;
    const size_t det_elems = 3ull * kDetHeight * kDetWidth;
    const size_t det_out_elems = static_cast<size_t>(4 + kDetNumClasses) * kDetAnchors;
    const size_t roi_elems = n_obj * 4ull * kRoiSize * kRoiSize;
    const size_t cdf_elems = static_cast<size_t>(kNumGroups) * kNumBins * kCdfGridSize;

    // Pass 1: compute total single-slab device size
    size_t off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t cur = off;
        off += align_up(bytes > 0 ? bytes : 1);
        return cur;
    };

    const size_t off_frame_in = reserve(max_frame_bytes_);
    const size_t off_frame_params = reserve(sizeof(FrameParams));
    const size_t off_quality_acc = reserve(8 * sizeof(double));
    const size_t off_quality_out = reserve(sizeof(QualityStats));

    const size_t off_wp_in = reserve(wp_elems * sizeof(float));
    const size_t off_wp_in_fp16 = reserve(wp_elems * sizeof(__half));
    const size_t off_wp_water_logits = reserve(wp_mask_elems * sizeof(float));
    const size_t off_wp_pres_logit = reserve(sizeof(float));
    const size_t off_water_mask = reserve(wp_mask_elems * sizeof(uint8_t));
    const size_t off_water_count = reserve(sizeof(uint32_t));
    const size_t off_water_post_out = reserve(sizeof(WaterPostOut));

    const size_t off_det_in = reserve(det_elems * sizeof(float));
    const size_t off_det_in_fp16 = reserve(det_elems * sizeof(__half));
    const size_t off_det_raw_out = reserve(det_out_elems * sizeof(float));
    const size_t off_det_candidates = reserve(n_cand * sizeof(BBox));
    const size_t off_det_cand_count = reserve(sizeof(uint32_t));
    const size_t off_boxes = reserve(n_obj * sizeof(BBox));
    const size_t off_num_boxes = reserve(sizeof(int32_t));
    const size_t off_groups = reserve(n_obj * sizeof(int64_t));

    const size_t off_roi_rgbm = reserve(roi_elems * sizeof(float));
    const size_t off_roi_rgbm_fp16 = reserve(roi_elems * sizeof(__half));
    const size_t off_geom = reserve(n_obj * kGeomDim * sizeof(float));
    const size_t off_sub_logits = reserve(n_obj * kNumBins * sizeof(float));
    const size_t off_probs = reserve(n_obj * kNumBins * sizeof(float));
    const size_t off_cdf_basis = reserve(cdf_elems * sizeof(float));
    const size_t off_cdf_basis_large = reserve(cdf_elems * sizeof(float));
    const size_t off_depth_out = reserve(sizeof(DepthEstimate));

    device_bytes_ = off;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_slab_), device_bytes_), "cudaMalloc(DeviceArena)");
    check_cuda(cudaMemset(device_slab_, 0, device_bytes_), "cudaMemset(DeviceArena)");
    malloc_count_ = 1;

    auto ptr_at = [&](size_t o) -> void* { return static_cast<void*>(device_slab_ + o); };

    d_frame_in = static_cast<uint8_t*>(ptr_at(off_frame_in));
    d_frame_params = static_cast<FrameParams*>(ptr_at(off_frame_params));
    d_quality_acc = static_cast<double*>(ptr_at(off_quality_acc));
    d_quality_out = static_cast<QualityStats*>(ptr_at(off_quality_out));

    d_wp_in = static_cast<float*>(ptr_at(off_wp_in));
    d_wp_in_fp16 = static_cast<__half*>(ptr_at(off_wp_in_fp16));
    d_wp_water_logits = static_cast<float*>(ptr_at(off_wp_water_logits));
    d_wp_pres_logit = static_cast<float*>(ptr_at(off_wp_pres_logit));
    d_water_mask = static_cast<uint8_t*>(ptr_at(off_water_mask));
    d_water_count = static_cast<uint32_t*>(ptr_at(off_water_count));
    d_water_post_out = static_cast<WaterPostOut*>(ptr_at(off_water_post_out));

    d_det_in = static_cast<float*>(ptr_at(off_det_in));
    d_det_in_fp16 = static_cast<__half*>(ptr_at(off_det_in_fp16));
    d_det_raw_out = static_cast<float*>(ptr_at(off_det_raw_out));
    d_det_candidates = static_cast<BBox*>(ptr_at(off_det_candidates));
    d_det_cand_count = static_cast<uint32_t*>(ptr_at(off_det_cand_count));
    d_boxes = static_cast<BBox*>(ptr_at(off_boxes));
    d_num_boxes = static_cast<int32_t*>(ptr_at(off_num_boxes));
    d_groups = static_cast<int64_t*>(ptr_at(off_groups));

    d_roi_rgbm = static_cast<float*>(ptr_at(off_roi_rgbm));
    d_roi_rgbm_fp16 = static_cast<__half*>(ptr_at(off_roi_rgbm_fp16));
    d_geom = static_cast<float*>(ptr_at(off_geom));
    d_sub_logits = static_cast<float*>(ptr_at(off_sub_logits));
    d_probs = static_cast<float*>(ptr_at(off_probs));
    d_cdf_basis = static_cast<float*>(ptr_at(off_cdf_basis));
    d_cdf_basis_large = static_cast<float*>(ptr_at(off_cdf_basis_large));
    d_depth_out = static_cast<DepthEstimate*>(ptr_at(off_depth_out));

    // Pinned host staging slab
    size_t hoff = 0;
    auto hreserve = [&](size_t bytes) -> size_t {
        const size_t cur = hoff;
        hoff += align_up(bytes > 0 ? bytes : 1);
        return cur;
    };

    const size_t hoff_fp = hreserve(sizeof(FrameParams));
    const size_t hoff_q = hreserve(sizeof(QualityStats));
    const size_t hoff_wp = hreserve(sizeof(WaterPostOut));
    const size_t hoff_dp = hreserve(sizeof(DepthEstimate));
    const size_t hoff_boxes = hreserve(n_obj * sizeof(BBox));
    const size_t hoff_nbox = hreserve(sizeof(int32_t));
    const size_t hoff_frame = hreserve(max_frame_bytes_);

    host_bytes_ = hoff;
    check_cuda(
        cudaHostAlloc(reinterpret_cast<void**>(&host_slab_), host_bytes_, cudaHostAllocDefault),
        "cudaHostAlloc(DeviceArena)"
    );
    std::memset(host_slab_, 0, host_bytes_);

    auto hptr_at = [&](size_t o) -> void* { return static_cast<void*>(host_slab_ + o); };
    h_frame_params = static_cast<FrameParams*>(hptr_at(hoff_fp));
    h_quality_out = static_cast<QualityStats*>(hptr_at(hoff_q));
    h_water_post_out = static_cast<WaterPostOut*>(hptr_at(hoff_wp));
    h_depth_out = static_cast<DepthEstimate*>(hptr_at(hoff_dp));
    h_boxes = static_cast<BBox*>(hptr_at(hoff_boxes));
    h_num_boxes = static_cast<int32_t*>(hptr_at(hoff_nbox));
    h_frame_staging = static_cast<uint8_t*>(hptr_at(hoff_frame));

    // Pre-populate analytical CDF basis tables with canonical ObjectTableConst
    upload_cdf_basis(ObjectTableConst{}, nullptr);
}

DeviceArena::~DeviceArena() {
    if (device_slab_ != nullptr) {
        cudaFree(device_slab_);
        device_slab_ = nullptr;
    }
    if (host_slab_ != nullptr) {
        cudaFreeHost(host_slab_);
        host_slab_ = nullptr;
    }
}

void DeviceArena::upload_cdf_basis(const ObjectTableConst& table, cudaStream_t stream) {
    const size_t stride = static_cast<size_t>(kNumBins) * kCdfGridSize;
    std::vector<float> h_basis_250(static_cast<size_t>(kNumGroups) * stride, 0.0f);
    std::vector<float> h_basis_435(static_cast<size_t>(kNumGroups) * stride, 0.0f);

    for (int32_t g = 0; g < kNumGroups; ++g) {
        const double mu = static_cast<double>(table.group_height_mean_cm[g]);
        const double sd = static_cast<double>(table.group_height_sd_cm[g]);
        build_cdf_basis_cpu(
            mu, sd, table.f_bin_edges, kNumBins, static_cast<double>(kDefaultCdfMaxCm),
            kCdfGridSize, h_basis_250.data() + static_cast<size_t>(g) * stride
        );
        build_cdf_basis_cpu(
            mu, sd, table.f_bin_edges, kNumBins, static_cast<double>(kLargeCdfMaxCm),
            kCdfGridSize, h_basis_435.data() + static_cast<size_t>(g) * stride
        );
    }

    const size_t nbytes = h_basis_250.size() * sizeof(float);
    if (stream != nullptr) {
        check_cuda(
            cudaMemcpyAsync(d_cdf_basis, h_basis_250.data(), nbytes, cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(d_cdf_basis)"
        );
        check_cuda(
            cudaMemcpyAsync(d_cdf_basis_large, h_basis_435.data(), nbytes, cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(d_cdf_basis_large)"
        );
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(upload_cdf_basis)");
    } else {
        check_cuda(
            cudaMemcpy(d_cdf_basis, h_basis_250.data(), nbytes, cudaMemcpyHostToDevice),
            "cudaMemcpy(d_cdf_basis)"
        );
        check_cuda(
            cudaMemcpy(d_cdf_basis_large, h_basis_435.data(), nbytes, cudaMemcpyHostToDevice),
            "cudaMemcpy(d_cdf_basis_large)"
        );
    }
}

}  // namespace floodwatch
