#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "config.hpp"
#include "image_ops.hpp"
#include "json_util.hpp"
#include "mqtt_client.hpp"
#include "npu_engine.hpp"
#include "state_machine.hpp"
#include "stream_server.hpp"

namespace {
std::atomic<bool> g_stop_requested{false};

void on_signal(int /*sig*/) {
    g_stop_requested.store(true);
}

double read_soc_temp_c() {
    std::ifstream ifs("/sys/class/thermal/thermal_zone0/temp");
    if (!ifs.is_open()) return 0.0;
    double v = 0.0;
    if (!(ifs >> v)) return 0.0;
    return (v > 200.0) ? (v / 1000.0) : v;
}
}  // namespace

namespace aig {

class AigServerApp {
public:
    AigServerApp(AigConfig cfg, bool use_mock, bool no_mqtt, bool enable_det, int npu_cluster)
        : cfg_(std::move(cfg)),
          use_mock_(use_mock),
          enable_det_(enable_det),
          npu_cluster_(npu_cluster),
          stream_(cfg_.aig_stream_port) {
        if (use_mock_) {
            engine_ = std::make_unique<MockNpuEngine>(cfg_.imgsz);
        } else {
            engine_ = std::make_unique<TcNdNpuEngine>(
                cfg_.model_dir, npu_cluster_, cfg_.so_file, cfg_.cmd_file, cfg_.param_file, cfg_.bgr_input);
        }

        for (const auto& cam : cfg_.cameras) {
            cameras_[cam] = std::make_shared<CameraStateMachine>(cam, cfg_.default_params);
        }

        mqtt_ = std::make_unique<MqttClient>(
            cfg_.team, cfg_.d3_ip, cfg_.mqtt_port, no_mqtt,
            [this](const JsonValue& cmd) { this->handle_cmd(cmd); });
    }

    void run() {
        mqtt_->connect();
        stream_.start();
        publish_aig_status();

        std::thread infer_thread(&AigServerApp::infer_loop, this);
        std::thread monitor_thread(&AigServerApp::monitor_loop, this);

        std::fprintf(stderr, "[INFO] AI-G server running (team=%s, model=%s, imgsz=%d)\n",
                     cfg_.team.c_str(), engine_model_name().c_str(), engine_imgsz());

        while (!g_stop_requested.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }

        stream_.stop();
        if (infer_thread.joinable()) infer_thread.join();
        if (monitor_thread.joinable()) monitor_thread.join();
        mqtt_->stop();
        std::fprintf(stderr, "[INFO] AI-G server stopped\n");
    }

private:
    struct LatestContext {
        FrameSlot slot;
        std::vector<Detection> dets;
        double infer_ms = 0.0;
    };

    AigConfig cfg_;
    bool use_mock_;
    bool enable_det_;
    int npu_cluster_;

    mutable std::mutex engine_mu_;
    std::unique_ptr<Stage1Engine> engine_;

    TcpStreamServer stream_;
    std::unique_ptr<MqttClient> mqtt_;

    mutable std::mutex cams_mu_;
    std::unordered_map<std::string, std::shared_ptr<CameraStateMachine>> cameras_;
    std::unordered_map<std::string, LatestContext> latest_ctx_;
    std::deque<double> npu_times_ms_;

    std::shared_ptr<CameraStateMachine> get_or_create_camera(const std::string& cam) {
        std::lock_guard<std::mutex> lk(cams_mu_);
        auto it = cameras_.find(cam);
        if (it != cameras_.end()) return it->second;
        auto sm = std::make_shared<CameraStateMachine>(cam, cfg_.default_params);
        cameras_[cam] = sm;
        return sm;
    }

    std::vector<std::shared_ptr<CameraStateMachine>> all_cameras() const {
        std::lock_guard<std::mutex> lk(cams_mu_);
        std::vector<std::shared_ptr<CameraStateMachine>> list;
        list.reserve(cameras_.size());
        for (const auto& kv : cameras_) list.push_back(kv.second);
        return list;
    }

    std::string engine_model_name() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return engine_->model_name();
    }

    int engine_imgsz() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return engine_->imgsz();
    }

    void process_slot(FrameSlot& slot) {
        using namespace std::chrono;
        auto t0 = steady_clock::now();

        std::vector<uint8_t> rgb;
        int dec_w = 0, dec_h = 0;
        if (!decode_jpeg_rgb(slot.jpeg_bytes.data(), slot.jpeg_bytes.size(), rgb, dec_w, dec_h)) {
            std::fprintf(stderr, "[WARN] Failed to decode JPEG from %s seq=%lld\n",
                         slot.cam.c_str(), static_cast<long long>(slot.seq));
            return;
        }

        auto sm = get_or_create_camera(slot.cam);
        CameraParams params = sm->get_params_snapshot();

        double npu_ms = 0.0;
        std::string model_name;
        std::vector<Detection> dets;
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            dets = engine_->infer(rgb.data(), dec_w, dec_h, params.conf, cfg_.iou, npu_ms);
            model_name = engine_->model_name();
        }

        double infer_ms = duration<double, std::milli>(steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(cams_mu_);
            npu_times_ms_.push_back(npu_ms);
            if (npu_times_ms_.size() > 50) npu_times_ms_.pop_front();
        }

        auto [events, status_changed] = sm->update(dets, slot.ts, infer_ms, slot.jpeg_bytes);
        for (const auto& ev : events) {
            mqtt_->publish_event(slot.cam, ev.json, ev.kind, ev.id, ev.label);
        }

        if (enable_det_) {
            mqtt_->publish_det(slot.cam, build_det_json(slot, infer_ms, dets));
        }

        if (sm->should_publish_frame(cfg_.frame_max_fps)) {
            auto overlay = render_overlay_jpeg(
                rgb.data(), dec_w, dec_h, dets, params.zone, infer_ms,
                cfg_.frame_out_w, cfg_.frame_out_h, cfg_.frame_jpeg_quality);
            mqtt_->publish_frame(slot.cam, overlay);
        }

        {
            std::lock_guard<std::mutex> lk(cams_mu_);
            latest_ctx_[slot.cam] = LatestContext{std::move(slot), std::move(dets), infer_ms};
        }

        if (status_changed) {
            double temp = read_soc_temp_c();
            mqtt_->publish_cam_status(sm->cam(), sm->build_status_json(model_name, temp, unix_now_sec()));
        }
    }

    static std::string build_det_json(const FrameSlot& slot, double infer_ms, const std::vector<Detection>& dets) {
        std::ostringstream oss;
        oss << "{"
            << "\"schema_version\":" << json_quote(SCHEMA_VERSION) << ","
            << "\"cam\":" << json_quote(slot.cam) << ","
            << "\"seq\":" << slot.seq << ","
            << "\"ts\":" << fmt_fixed(slot.ts, 3) << ","
            << "\"infer_ms\":" << fmt_fixed(infer_ms, 1) << ","
            << "\"detections\":[";
        for (size_t i = 0; i < dets.size(); ++i) {
            if (i > 0) oss << ',';
            const auto& d = dets[i];
            oss << "{"
                << "\"cls_id\":" << d.cls_id << ","
                << "\"label\":" << json_quote(d.label) << ","
                << "\"conf\":" << fmt_fixed(d.conf, 3) << ","
                << "\"box\":["
                << fmt_fixed(d.box[0], 4) << ","
                << fmt_fixed(d.box[1], 4) << ","
                << fmt_fixed(d.box[2], 4) << ","
                << fmt_fixed(d.box[3], 4) << "]}";
        }
        oss << "]}";
        return oss.str();
    }

    void publish_aig_status() {
        double avg_npu = 0.0;
        {
            std::lock_guard<std::mutex> lk(cams_mu_);
            if (!npu_times_ms_.empty()) {
                for (double v : npu_times_ms_) avg_npu += v;
                avg_npu /= static_cast<double>(npu_times_ms_.size());
            }
        }
        std::vector<std::string> active;
        for (const auto& sm : all_cameras()) {
            if (sm->is_online()) active.push_back(sm->cam());
        }

        std::ostringstream oss;
        oss << "{"
            << "\"schema_version\":" << json_quote(SCHEMA_VERSION) << ","
            << "\"online\":true,"
            << "\"model\":" << json_quote(engine_model_name()) << ","
            << "\"imgsz\":" << engine_imgsz() << ","
            << "\"npu_ms\":" << fmt_fixed(avg_npu, 1) << ","
            << "\"temp\":" << fmt_fixed(read_soc_temp_c(), 1) << ","
            << "\"cams\":" << json_string_array(active) << ","
            << "\"ts\":" << fmt_fixed(unix_now_sec(), 3)
            << "}";
        mqtt_->publish_aig_status(oss.str());
    }

    void infer_loop() {
        while (!g_stop_requested.load()) {
            auto slot = stream_.pop_latest_frame(200);
            if (!slot.has_value()) continue;
            try {
                process_slot(*slot);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ERROR] Frame processing error: %s\n", ex.what());
            }
        }
    }

    void monitor_loop() {
        using namespace std::chrono;
        auto last_hb = steady_clock::now();
        while (!g_stop_requested.load()) {
            std::this_thread::sleep_for(milliseconds(500));
            if (g_stop_requested.load()) break;

            auto now_steady = steady_clock::now();
            bool heartbeat = duration<double>(now_steady - last_hb).count() >= cfg_.status_interval_sec;
            if (heartbeat) last_hb = now_steady;

            double now_unix = unix_now_sec();
            double temp = read_soc_temp_c();
            std::string model_name = engine_model_name();

            for (const auto& sm : all_cameras()) {
                auto last_ts = stream_.get_last_recv_ts(sm->cam());
                bool timed_out = last_ts.has_value() && ((now_unix - *last_ts) >= cfg_.cam_timeout_sec);
                bool transitioned = timed_out ? sm->mark_offline() : false;
                if (transitioned || heartbeat) {
                    mqtt_->publish_cam_status(sm->cam(), sm->build_status_json(model_name, temp, now_unix));
                }
            }
            if (heartbeat) {
                publish_aig_status();
            }
        }
    }

    void handle_cmd(const JsonValue& cmd) {
        std::string target = cmd.get_string("target", "all");
        std::vector<std::shared_ptr<CameraStateMachine>> targets =
            (target == "all") ? all_cameras() : std::vector<std::shared_ptr<CameraStateMachine>>{get_or_create_camera(target)};
        std::string model_name = engine_model_name();
        double temp = read_soc_temp_c();

        if (const auto* settings = cmd.get("set"); settings && settings->is_object()) {
            if (target == "all") {
                std::lock_guard<std::mutex> lk(cams_mu_);
                CameraStateMachine tmp("_default", cfg_.default_params);
                tmp.apply_set(*settings);
                cfg_.default_params = tmp.get_params_snapshot();
            }
            for (const auto& sm : targets) {
                sm->apply_set(*settings);
                CameraParams snap = sm->get_params_snapshot();
                std::fprintf(stderr, "[INFO] Applied cmd.set to %s (conf=%.2f, need=%d, miss=%d)\n",
                             sm->cam().c_str(), snap.conf, snap.need, snap.miss);
                mqtt_->publish_cam_status(sm->cam(), sm->build_status_json(model_name, temp, unix_now_sec()));
            }
        }

        if (cmd.get_bool("capture_now", false)) {
            for (const auto& sm : targets) {
                std::optional<LatestContext> ctx_copy;
                {
                    std::lock_guard<std::mutex> lk(cams_mu_);
                    auto it = latest_ctx_.find(sm->cam());
                    if (it != latest_ctx_.end()) ctx_copy = it->second;
                }
                if (!ctx_copy.has_value()) continue;
                auto ev = sm->force_capture(ctx_copy->dets, ctx_copy->slot.ts,
                                            ctx_copy->infer_ms, ctx_copy->slot.jpeg_bytes);
                if (ev.has_value()) {
                    mqtt_->publish_event(sm->cam(), ev->json, ev->kind, ev->id, ev->label);
                    mqtt_->publish_cam_status(sm->cam(), sm->build_status_json(model_name, temp, unix_now_sec()));
                }
            }
        }

        std::string reload_dir = cmd.get_string("reload_model", "");
        if (!reload_dir.empty() && !use_mock_) {
            try {
                auto next_engine = std::make_unique<TcNdNpuEngine>(
                    reload_dir, npu_cluster_, cfg_.so_file, cfg_.cmd_file, cfg_.param_file, cfg_.bgr_input);
                {
                    std::lock_guard<std::mutex> lk(engine_mu_);
                    engine_ = std::move(next_engine);
                }
                publish_aig_status();
                std::fprintf(stderr, "[INFO] Reloaded NPU model from %s\n", reload_dir.c_str());
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ERROR] reload_model failed: %s\n", ex.what());
            }
        }
    }
};

}  // namespace aig

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string config_path;
    bool use_mock = false;
    bool no_mqtt = false;
    bool enable_det = true;
    bool force_bgr = false;
    int npu_cluster = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--mock") {
            use_mock = true;
        } else if (arg == "--no-mqtt") {
            no_mqtt = true;
        } else if (arg == "--no-det") {
            enable_det = false;
        } else if (arg == "--bgr") {
            force_bgr = true;
        } else if (arg == "--npu-cluster" && i + 1 < argc) {
            npu_cluster = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage: %s [--config path] [--mock] [--no-mqtt] [--no-det] [--bgr] [--npu-cluster 0|1]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    try {
        aig::AigConfig cfg = aig::AigConfig::load(config_path);
        if (force_bgr) cfg.bgr_input = true;
        aig::AigServerApp app(std::move(cfg), use_mock, no_mqtt, enable_det, npu_cluster);
        app.run();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FATAL] %s\n", ex.what());
        return 1;
    }
}
