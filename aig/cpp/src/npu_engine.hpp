#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "../third_party/ndnpu/npu_api.h"
}

#include "config.hpp"
#include "image_ops.hpp"

namespace aig {

class Stage1Engine {
public:
    virtual ~Stage1Engine() = default;
    virtual std::string model_name() const = 0;
    virtual int imgsz() const = 0;
    virtual std::vector<Detection> infer(
        const uint8_t* rgb, int orig_w, int orig_h,
        double conf_thresh, double iou_thresh, double& out_npu_ms) = 0;
};

class MockNpuEngine final : public Stage1Engine {
public:
    explicit MockNpuEngine(int imgsz = 512, std::string name = "mock_yolov8n_imgsz512")
        : imgsz_(imgsz), model_name_(std::move(name)) {}

    std::string model_name() const override { return model_name_; }
    int imgsz() const override { return imgsz_; }

    std::vector<Detection> infer(
        const uint8_t* /*rgb*/, int orig_w, int orig_h,
        double conf_thresh, double /*iou_thresh*/, double& out_npu_ms) override {
        out_npu_ms = 8.5;
        if (orig_w <= 0 || orig_h <= 0 || conf_thresh > 0.95) {
            return {};
        }
        Detection d;
        d.cls_id = 4;
        d.label = "10000_F";
        d.conf = 0.95f;
        d.box = {0.25f, 0.25f, 0.75f, 0.75f};
        return {d};
    }

private:
    int imgsz_;
    std::string model_name_;
};

class TcNdNpuEngine final : public Stage1Engine {
public:
    TcNdNpuEngine(const std::string& model_dir,
                  int cluster_idx = 0,
                  const std::string& so_hint = "net.so",
                  const std::string& cmd_hint = "",
                  const std::string& param_hint = "",
                  bool bgr_input = false)
        : model_dir_(model_dir), cluster_idx_(cluster_idx), bgr_input_(bgr_input) {
        load_library();
        resolve_files(so_hint, cmd_hint, param_hint);

        npu_ = fn_npu_open_(cluster_idx_);
        if (!npu_) {
            cleanup();
            throw std::runtime_error("npu_open failed on cluster " + std::to_string(cluster_idx_));
        }

        net_ = fn_network_load_from_file_(
            npu_,
            const_cast<char*>(so_path_.c_str()),
            const_cast<char*>(cmd_path_.c_str()),
            const_cast<char*>(param_path_.c_str()));
        if (!net_) {
            cleanup();
            throw std::runtime_error("network_load_from_file failed for " + model_dir_);
        }

        fn_network_set_color_format_(net_, NPU_COLOR_RGB);
        nn_w_ = fn_network_get_input_width_(net_);
        nn_h_ = fn_network_get_input_height_(net_);
        if (nn_w_ <= 0 || nn_h_ <= 0) {
            cleanup();
            throw std::runtime_error("Invalid NPU network input size");
        }

        // NnNeuralNetwork.c aligns RGB24 width to 16 pixels
        aligned_w_ = (nn_w_ % 16 == 0) ? nn_w_ : ((nn_w_ / 16 + 1) * 16);
        int in_size = 3 * aligned_w_ * nn_h_;
        int out_size = fn_network_get_output_size_(net_);

        in_buf_ = fn_buffer_alloc_(npu_, in_size);
        out_buf_ = fn_buffer_alloc_(npu_, out_size);
        if (!in_buf_ || !out_buf_) {
            cleanup();
            throw std::runtime_error("NPU DMA buffer_alloc failed");
        }

        if (net_->methods && net_->methods->get_network_name) {
            const char* n = net_->methods->get_network_name();
            if (n && n[0] != '\0') model_name_ = n;
        }
        if (model_name_.empty()) {
            model_name_ = basename_of(model_dir_);
        }
    }

    ~TcNdNpuEngine() override { cleanup(); }

    std::string model_name() const override { return model_name_; }
    int imgsz() const override { return nn_w_; }

    std::vector<Detection> infer(
        const uint8_t* rgb, int orig_w, int orig_h,
        double conf_thresh, double /*iou_thresh*/, double& out_npu_ms) override {
        char* dst = fn_buffer_get_addr_(in_buf_);
        if (!dst) {
            throw std::runtime_error("buffer_get_addr returned null");
        }

        letterbox_rgb24(rgb, orig_w, orig_h, reinterpret_cast<uint8_t*>(dst),
                        nn_w_, nn_h_, aligned_w_, 114, bgr_input_);

        npu_err_bits_t err_status{};
        npu_perf_t perf{};
        int rc = fn_network_run_(net_, in_buf_, out_buf_, &err_status, NPU_RUN_SYNC, &perf, 1000);
        if (rc < 0) {
            throw std::runtime_error("network_run failed with code " + std::to_string(rc));
        }
        out_npu_ms = static_cast<double>(perf.elapsed_in_us) / 1000.0;

        enlight_objs_t objs{};
        if (fn_network_get_type_(net_) == TELECHIPS_NPU_POST_DETECTOR) {
            fn_network_run_postprocess_(net_, out_buf_, &objs);
        }

        std::vector<Detection> dets;
        const auto& classes = get_classes();
        int count = std::max(0, std::min(objs.cnt, 256));
        for (int i = 0; i < count; ++i) {
            const enlight_obj_t& obj = objs.obj[i];
            if (obj.score < static_cast<float>(conf_thresh)) continue;

            int raw_cls = static_cast<int>(obj.cls);
            int cls_id = raw_cls - 1;  // 1..8 -> 0..7 (AIG_D3_INTERFACE_SPEC 규격)
            if (cls_id < 0 || cls_id >= static_cast<int>(classes.size())) continue;

            Detection d;
            d.cls_id = cls_id;
            d.label = classes[cls_id];
            d.conf = obj.score;
            d.box = unletterbox_box(obj.x_min, obj.y_min, obj.x_max, obj.y_max, orig_w, orig_h, nn_w_);
            dets.push_back(std::move(d));
        }

        std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
            return a.conf > b.conf;
        });
        return dets;
    }

private:
    std::string model_dir_;
    int cluster_idx_ = 0;
    bool bgr_input_ = false;
    std::string so_path_;
    std::string cmd_path_;
    std::string param_path_;
    std::string model_name_;

    void* dl_ = nullptr;
    npu_t* npu_ = nullptr;
    npu_net_t* net_ = nullptr;
    npu_buf_t* in_buf_ = nullptr;
    npu_buf_t* out_buf_ = nullptr;
    int nn_w_ = 512;
    int nn_h_ = 512;
    int aligned_w_ = 512;

    npu_t* (*fn_npu_open_)(int) = nullptr;
    int (*fn_npu_close_)(npu_t*) = nullptr;
    npu_net_t* (*fn_network_load_from_file_)(npu_t*, char*, char*, char*) = nullptr;
    int (*fn_network_set_color_format_)(npu_net_t*, int) = nullptr;
    int (*fn_network_get_input_width_)(npu_net_t*) = nullptr;
    int (*fn_network_get_input_height_)(npu_net_t*) = nullptr;
    int (*fn_network_get_output_size_)(npu_net_t*) = nullptr;
    int (*fn_network_get_type_)(npu_net_t*) = nullptr;
    int (*fn_network_run_)(npu_net_t*, npu_buf_t*, npu_buf_t*, npu_err_bits_t*, npu_run_mode_t, npu_perf_t*, int) = nullptr;
    int (*fn_network_run_postprocess_)(npu_net_t*, npu_buf_t*, void*) = nullptr;
    int (*fn_network_close_)(npu_net_t*) = nullptr;
    npu_buf_t* (*fn_buffer_alloc_)(npu_t*, int) = nullptr;
    int (*fn_buffer_close_)(npu_buf_t*) = nullptr;
    char* (*fn_buffer_get_addr_)(npu_buf_t*) = nullptr;

    template <typename Fn>
    void load_sym(Fn& out, const char* name) {
        out = reinterpret_cast<Fn>(dlsym(dl_, name));
        if (!out) {
            throw std::runtime_error(std::string("Missing symbol in libtcndnpu.so.1: ") + name);
        }
    }

    void load_library() {
        dl_ = dlopen("/usr/lib/libtcndnpu.so.1", RTLD_NOW);
        if (!dl_) dl_ = dlopen("libtcndnpu.so.1", RTLD_NOW);
        if (!dl_) {
            const char* err = dlerror();
            throw std::runtime_error(std::string("Failed to load libtcndnpu.so.1: ") + (err ? err : "unknown"));
        }
        load_sym(fn_npu_open_, "npu_open");
        load_sym(fn_npu_close_, "npu_close");
        load_sym(fn_network_load_from_file_, "network_load_from_file");
        load_sym(fn_network_set_color_format_, "network_set_color_format");
        load_sym(fn_network_get_input_width_, "network_get_input_width");
        load_sym(fn_network_get_input_height_, "network_get_input_height");
        load_sym(fn_network_get_output_size_, "network_get_output_size");
        load_sym(fn_network_get_type_, "network_get_type");
        load_sym(fn_network_run_, "network_run");
        load_sym(fn_network_run_postprocess_, "network_run_postprocess");
        load_sym(fn_network_close_, "network_close");
        load_sym(fn_buffer_alloc_, "buffer_alloc");
        load_sym(fn_buffer_close_, "buffer_close");
        load_sym(fn_buffer_get_addr_, "buffer_get_addr");
    }

    static bool file_exists(const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (f) {
            std::fclose(f);
            return true;
        }
        return false;
    }

    static std::string join_path(const std::string& dir, const std::string& file) {
        if (dir.empty()) return file;
        if (dir.back() == '/') return dir + file;
        return dir + "/" + file;
    }

    static std::string basename_of(std::string p) {
        while (p.size() > 1 && p.back() == '/') p.pop_back();
        size_t pos = p.find_last_of('/');
        return (pos == std::string::npos) ? p : p.substr(pos + 1);
    }

    void resolve_files(const std::string& so_hint, const std::string& cmd_hint, const std::string& param_hint) {
        if (!so_hint.empty() && file_exists(join_path(model_dir_, so_hint))) {
            so_path_ = join_path(model_dir_, so_hint);
        }
        if (!cmd_hint.empty() && file_exists(join_path(model_dir_, cmd_hint))) {
            cmd_path_ = join_path(model_dir_, cmd_hint);
        }
        if (!param_hint.empty() && file_exists(join_path(model_dir_, param_hint))) {
            param_path_ = join_path(model_dir_, param_hint);
        }

        // Standard Telechips EnlightSDK defaults
        static const char* kCmdDefaults[] = {"npu_cmd.bin", "cmd.bin"};
        static const char* kParamDefaults[] = {"quantized_network.bin", "param.bin", "weight.bin", "net.bin"};
        for (const char* name : kCmdDefaults) {
            if (cmd_path_.empty() && file_exists(join_path(model_dir_, name))) {
                cmd_path_ = join_path(model_dir_, name);
            }
        }
        for (const char* name : kParamDefaults) {
            if (param_path_.empty() && file_exists(join_path(model_dir_, name))) {
                param_path_ = join_path(model_dir_, name);
            }
        }

        // Fallback directory scan for custom .so / .bin names
        if (so_path_.empty() || cmd_path_.empty() || param_path_.empty()) {
            DIR* d = opendir(model_dir_.c_str());
            if (!d) {
                throw std::runtime_error("Cannot open NPU model directory: " + model_dir_);
            }
            std::vector<std::string> bins;
            struct dirent* ent = nullptr;
            while ((ent = readdir(d)) != nullptr) {
                std::string name(ent->d_name);
                if (name.size() > 3 && name.compare(name.size() - 3, 3, ".so") == 0) {
                    if (so_path_.empty()) so_path_ = join_path(model_dir_, name);
                } else if (name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0) {
                    bins.push_back(name);
                }
            }
            closedir(d);

            for (const auto& b : bins) {
                if (cmd_path_.empty() && b.find("cmd") != std::string::npos) {
                    cmd_path_ = join_path(model_dir_, b);
                } else if (param_path_.empty() && join_path(model_dir_, b) != cmd_path_) {
                    param_path_ = join_path(model_dir_, b);
                }
            }
        }

        if (so_path_.empty() || cmd_path_.empty() || param_path_.empty()) {
            throw std::runtime_error("Missing NPU model files (.so, cmd .bin, param .bin) in " + model_dir_);
        }
    }

    void cleanup() {
        if (in_buf_ && fn_buffer_close_) { fn_buffer_close_(in_buf_); in_buf_ = nullptr; }
        if (out_buf_ && fn_buffer_close_) { fn_buffer_close_(out_buf_); out_buf_ = nullptr; }
        if (net_ && fn_network_close_) { fn_network_close_(net_); net_ = nullptr; }
        if (npu_ && fn_npu_close_) { fn_npu_close_(npu_); npu_ = nullptr; }
        if (dl_) { dlclose(dl_); dl_ = nullptr; }
    }
};

}  // namespace aig
