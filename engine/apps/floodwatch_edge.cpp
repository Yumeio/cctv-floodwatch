#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "floodwatch/flood_engine.hpp"

using namespace floodwatch;
namespace fs = std::filesystem;

namespace {

constexpr const char* kLevelNames[kNumLevels] = {"b0", "b1", "b2", "b3", "b4"};

void print_usage() {
    std::printf(
        "FloodWatch Phase 4 Standalone C++20/CUDA/TensorRT 10 Edge CLI\n"
        "Usage:\n"
        "  floodwatch_edge --models-dir <dir> --input <image|folder> [--trt-lib-dir <dir>]\n"
        "                  [--no-early-exit] [--no-graphs] [--temporal] [--warmup N]\n"
        "  floodwatch_edge --models-dir <dir> --video <file|rtsp://...> --width W --height H [--temporal]\n"
    );
}

void print_json_line(const std::string& name, const FloodResult& r) {
    const char* lvl = kLevelNames[r.level_id >= 0 && r.level_id < kNumLevels ? r.level_id : 0];
    const char* dlvl = kLevelNames[r.display_level_id >= 0 && r.display_level_id < kNumLevels ? r.display_level_id : 0];
    std::printf(
        "{\"name\":\"%s\",\"is_flooded\":%s,\"early_exit\":%s,\"abstained\":%s,"
        "\"presence\":%.4f,\"water_fraction\":%.5f,\"score\":%.4f,"
        "\"has_depth\":%s,\"estimate_cm\":%.2f,\"smoothed_cm\":%.2f,\"interval_cm\":[%.2f,%.2f],"
        "\"level\":\"%s\",\"display_level\":\"%s\",\"n_evidence\":%d,"
        "\"graph_a_ms\":%.2f,\"graph_b_ms\":%.2f,\"total_ms\":%.2f}\n",
        name.c_str(),
        r.is_flooded ? "true" : "false",
        r.early_exit ? "true" : "false",
        r.abstained ? "true" : "false",
        r.water.presence,
        r.water.water_fraction,
        r.water.flood_score,
        r.has_depth ? "true" : "false",
        r.estimate_cm,
        r.smoothed_cm,
        r.depth.p10_cm,
        r.depth.p90_cm,
        lvl,
        dlvl,
        r.depth.n_evidence,
        r.graph_a_ms,
        r.graph_b_ms,
        r.total_ms
    );
}

}  // namespace

int main(int argc, char** argv) {
    EngineConfig cfg{};
    std::string input_path;
    std::string video_path;
    int video_w = 1280;
    int video_h = 720;
    int warmup = 3;
    bool quiet_jsonl = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--models-dir" && i + 1 < argc) cfg.models_dir = argv[++i];
        else if (arg == "--trt-lib-dir" && i + 1 < argc) cfg.trt_lib_dir = argv[++i];
        else if (arg == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (arg == "--video" && i + 1 < argc) video_path = argv[++i];
        else if (arg == "--width" && i + 1 < argc) video_w = std::atoi(argv[++i]);
        else if (arg == "--height" && i + 1 < argc) video_h = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--no-early-exit") cfg.enable_early_exit = false;
        else if (arg == "--no-graphs") cfg.enable_cuda_graphs = false;
        else if (arg == "--temporal") cfg.enable_temporal = true;
        else if (arg == "--quiet") quiet_jsonl = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        }
    }

    if (input_path.empty() && video_path.empty()) {
        print_usage();
        return 1;
    }

    try {
        FloodEngine engine(cfg);
        std::fprintf(
            stderr,
            "[floodwatch_edge] TensorRT %d | Dual CUDA Graphs: %s | Arena: %.2f MB (%d alloc)\n",
            engine.trt_version(),
            engine.cuda_graphs_active() ? "ON" : "OFF",
            engine.arena().device_bytes() / (1024.0 * 1024.0),
            engine.arena().malloc_count()
        );

        // Video / RTSP mode via FFmpeg raw RGB24 pipe (zero OpenCV/PyTorch runtime dependency)
        if (!video_path.empty()) {
            const std::string cmd =
                "ffmpeg -loglevel error -i \"" + video_path + "\" -vf scale=" +
                std::to_string(video_w) + ":" + std::to_string(video_h) +
                " -f rawvideo -pix_fmt rgb24 -";
#if defined(_WIN32)
            FILE* pipe = _popen(cmd.c_str(), "rb");
#else
            FILE* pipe = popen(cmd.c_str(), "r");
#endif
            if (!pipe) {
                std::fprintf(stderr, "Failed to launch ffmpeg for %s\n", video_path.c_str());
                return 2;
            }
            const size_t frame_bytes = static_cast<size_t>(video_w) * video_h * 3;
            std::vector<uint8_t> buf(frame_bytes);
            int frame_idx = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (std::fread(buf.data(), 1, frame_bytes, pipe) == frame_bytes) {
                FrameView fv{buf.data(), video_w, video_h, 3, video_w * 3, 0};
                const FloodResult r = engine.process_frame(fv, frame_idx / 30.0);
                if (!quiet_jsonl) print_json_line("frame_" + std::to_string(frame_idx), r);
                frame_idx++;
            }
            const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#if defined(_WIN32)
            _pclose(pipe);
#else
            pclose(pipe);
#endif
            std::fprintf(stderr, "[floodwatch_edge] Processed %d frames in %.2fs (%.2f FPS)\n",
                         frame_idx, wall_s, frame_idx / std::max(wall_s, 1e-6));
            return 0;
        }

        // Image / folder mode
        std::vector<fs::path> files;
        fs::path p(input_path);
        if (fs::is_directory(p)) {
            for (const auto& entry : fs::directory_iterator(p)) {
                if (!entry.is_regular_file()) continue;
                auto ext = entry.path().extension().string();
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".JPG" || ext == ".PNG") {
                    files.push_back(entry.path());
                }
            }
        } else if (fs::is_regular_file(p)) {
            files.push_back(p);
        } else {
            std::fprintf(stderr, "Input path not found: %s\n", input_path.c_str());
            return 2;
        }

        struct LoadedImg {
            std::string name;
            int w, h;
            std::vector<uint8_t> rgb;
        };
        std::vector<LoadedImg> imgs;
        imgs.reserve(files.size());
        for (const auto& fp : files) {
            int w = 0, h = 0, ch = 0;
            uint8_t* data = stbi_load(fp.string().c_str(), &w, &h, &ch, 3);
            if (!data) continue;
            LoadedImg li{};
            li.name = fp.filename().string();
            li.w = w;
            li.h = h;
            li.rgb.assign(data, data + static_cast<size_t>(w) * h * 3);
            stbi_image_free(data);
            imgs.push_back(std::move(li));
        }

        for (int i = 0; i < warmup && !imgs.empty(); ++i) {
            const auto& li = imgs[i % imgs.size()];
            FrameView fv{li.rgb.data(), li.w, li.h, 3, li.w * 3, 0};
            engine.process_frame(fv, 0.0);
        }

        int early_exits = 0;
        int flooded_cnt = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < imgs.size(); ++i) {
            const auto& li = imgs[i];
            FrameView fv{li.rgb.data(), li.w, li.h, 3, li.w * 3, 0};
            const FloodResult r = engine.process_frame(fv, static_cast<double>(i));
            early_exits += r.early_exit;
            flooded_cnt += r.is_flooded;
            if (!quiet_jsonl) print_json_line(li.name, r);
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(
            stderr,
            "[floodwatch_edge] %zu images | %.3f s | %.2f FPS | flooded=%d | early_exit=%d/%zu\n",
            imgs.size(), wall_s, imgs.size() / std::max(wall_s, 1e-6),
            flooded_cnt, early_exits, imgs.size()
        );
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[floodwatch_edge] ERROR: %s\n", ex.what());
        return 1;
    }
}
