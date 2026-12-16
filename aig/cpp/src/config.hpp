#pragma once

#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_util.hpp"

namespace aig {

inline constexpr const char* SCHEMA_VERSION = "1.0";

inline const std::vector<std::string>& get_classes() {
    static const std::vector<std::string> kClasses = {
        "1000_F", "1000_B",
        "5000_F", "5000_B",
        "10000_F", "10000_B",
        "50000_F", "50000_B",
    };
    return kClasses;
}

inline int class_to_id(const std::string& label) {
    const auto& classes = get_classes();
    for (size_t i = 0; i < classes.size(); ++i) {
        if (classes[i] == label) return static_cast<int>(i);
    }
    return -1;
}

struct CameraParams {
    double conf = 0.60;
    std::vector<std::string> watch = get_classes();
    std::array<float, 4> zone = {0.0f, 0.0f, 1.0f, 1.0f};
    int need = 3;
    int miss = 5;
};

struct AigConfig {
    std::string schema_version = SCHEMA_VERSION;
    std::string team = "smtm";
    std::string d3_ip = "10.10.16.101";
    int mqtt_port = 1883;
    int aig_stream_port = 5000;
    std::vector<std::string> cameras = {"cam1", "cam2"};

    std::string model_dir = "/home/root/smtm_v8n_512_ft/";
    std::string so_file = "net.so";
    std::string cmd_file;
    std::string param_file;
    int imgsz = 512;
    double iou = 0.45;
    bool bgr_input = false;
    CameraParams default_params;

    double cam_timeout_sec = 3.0;
    double status_interval_sec = 5.0;
    double frame_max_fps = 10.0;
    int frame_out_w = 480;
    int frame_out_h = 360;
    int frame_jpeg_quality = 60;

    std::string client_id() const { return team + "-aig"; }

    static AigConfig load(const std::string& path) {
        AigConfig cfg;
        if (path.empty()) return cfg;

        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open config file: " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        JsonValue root = parse_json(oss.str());

        cfg.schema_version = root.get_string("schema_version", SCHEMA_VERSION);
        cfg.team = root.get_string("team", root.get_string("SMTM_TEAM", "smtm"));

        if (const auto* net = root.get("network")) {
            cfg.d3_ip = net->get_string("d3_ip", "10.10.16.101");
            cfg.mqtt_port = net->get_int("mqtt_port", 1883);
            cfg.aig_stream_port = net->get_int("aig_stream_port", 5000);
        }

        if (const auto* cams = root.get("cameras"); cams && cams->is_array() && !cams->arr_val.empty()) {
            cfg.cameras.clear();
            for (const auto& c : cams->arr_val) {
                if (c.is_string() && !c.str_val.empty()) cfg.cameras.push_back(c.str_val);
            }
        }

        if (const auto* s1 = root.get("stage1_aig")) {
            cfg.model_dir = s1->get_string("model_dir", cfg.model_dir);
            cfg.so_file = s1->get_string("so_file", "net.so");
            cfg.cmd_file = s1->get_string("cmd_file", "");
            cfg.param_file = s1->get_string("param_file", "");
            cfg.imgsz = s1->get_int("imgsz", 512);
            cfg.iou = s1->get_double("iou", 0.45);
            cfg.bgr_input = s1->get_bool("bgr_input", false);
            cfg.default_params.conf = s1->get_double("conf", 0.60);
            cfg.default_params.need = s1->get_int("need", 3);
            cfg.default_params.miss = s1->get_int("miss", 5);

            if (const auto* z = s1->get("zone"); z && z->is_array() && z->arr_val.size() == 4) {
                for (size_t i = 0; i < 4; ++i) {
                    cfg.default_params.zone[i] = static_cast<float>(z->arr_val[i].num_val);
                }
            }
            if (const auto* w = s1->get("watch"); w && w->is_array() && !w->arr_val.empty()) {
                cfg.default_params.watch.clear();
                for (const auto& item : w->arr_val) {
                    if (item.is_string()) cfg.default_params.watch.push_back(item.str_val);
                }
            }
        }
        return cfg;
    }
};

}  // namespace aig
