#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "config.hpp"
#include "image_ops.hpp"
#include "json_util.hpp"

namespace aig {

inline bool in_zone(const std::array<float, 4>& box, const std::array<float, 4>& zone) {
    float cx = (box[0] + box[2]) * 0.5f;
    float cy = (box[1] + box[3]) * 0.5f;
    return cx >= zone[0] && cx <= zone[2] && cy >= zone[1] && cy <= zone[3];
}

struct EmittedEvent {
    std::string id;
    std::string kind;
    std::string label;
    std::string json;
};

class CameraStateMachine {
public:
    CameraStateMachine(std::string cam, CameraParams params)
        : cam_(std::move(cam)), params_(std::move(params)) {}

    const std::string& cam() const { return cam_; }

    CameraParams get_params_snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return params_;
    }

    bool is_online() const {
        std::lock_guard<std::mutex> lk(mu_);
        return online_;
    }

    void apply_set(const JsonValue& settings) {
        std::lock_guard<std::mutex> lk(mu_);
        if (const auto* v = settings.get("conf"); v && v->is_number()) {
            params_.conf = std::max(0.01, std::min(0.99, v->num_val));
        }
        if (const auto* v = settings.get("watch"); v && v->is_array()) {
            params_.watch.clear();
            for (const auto& item : v->arr_val) {
                if (item.is_string()) params_.watch.push_back(item.str_val);
            }
        }
        if (const auto* v = settings.get("zone"); v && v->is_array() && v->arr_val.size() == 4) {
            for (size_t i = 0; i < 4; ++i) {
                params_.zone[i] = static_cast<float>(v->arr_val[i].num_val);
            }
        }
        if (const auto* v = settings.get("need"); v && v->is_number()) {
            params_.need = std::max(1, static_cast<int>(v->num_val));
        }
        if (const auto* v = settings.get("miss"); v && v->is_number()) {
            params_.miss = std::max(1, static_cast<int>(v->num_val));
        }
    }

    std::pair<std::vector<EmittedEvent>, bool> update(
        const std::vector<Detection>& dets,
        double ts,
        double infer_ms,
        const std::vector<uint8_t>& clean_jpeg_bytes) {
        using namespace std::chrono;
        double mono = duration<double>(steady_clock::now().time_since_epoch()).count();

        std::lock_guard<std::mutex> lk(mu_);
        bool prev_online = online_;
        std::vector<std::string> prev_present;
        for (const auto& kv : present_) prev_present.push_back(kv.first);

        online_ = true;
        frame_times_.push_back(mono);
        if (frame_times_.size() > 30) frame_times_.pop_front();
        infer_times_ms_.push_back(infer_ms);
        if (infer_times_ms_.size() > 30) infer_times_ms_.pop_front();

        std::unordered_set<std::string> watch_set(params_.watch.begin(), params_.watch.end());
        std::map<std::string, std::vector<Detection>> grouped;
        for (const auto& d : dets) {
            if (d.conf >= params_.conf && watch_set.count(d.label) && in_zone(d.box, params_.zone)) {
                grouped[d.label].push_back(d);
            }
        }

        std::vector<EmittedEvent> events;
        for (auto& kv : grouped) {
            const std::string& label = kv.first;
            auto& grp = kv.second;
            std::sort(grp.begin(), grp.end(), [](const Detection& a, const Detection& b) {
                return a.conf > b.conf;
            });

            miss_counts_[label] = 0;
            if (present_.count(label)) {
                hit_counts_[label] = 0;
            } else {
                int hits = ++hit_counts_[label];
                if (hits >= params_.need) {
                    hit_counts_[label] = 0;
                    present_[label] = ts;
                    events.push_back(build_enter_event(grp[0], static_cast<int>(grp.size()),
                                                       ts, infer_ms, clean_jpeg_bytes));
                }
            }
        }

        for (auto& kv : hit_counts_) {
            if (!grouped.count(kv.first)) kv.second = 0;
        }

        std::vector<std::string> to_leave;
        for (const auto& kv : present_) {
            if (!grouped.count(kv.first)) {
                int misses = ++miss_counts_[kv.first];
                if (misses >= params_.miss) {
                    to_leave.push_back(kv.first);
                }
            }
        }
        for (const auto& label : to_leave) {
            double enter_ts = present_[label];
            present_.erase(label);
            miss_counts_.erase(label);
            events.push_back(build_leave_event(label, enter_ts, ts, infer_ms));
        }

        std::vector<std::string> curr_present;
        for (const auto& kv : present_) curr_present.push_back(kv.first);
        bool changed = (!prev_online) || (curr_present != prev_present);
        return {std::move(events), changed};
    }

    std::optional<EmittedEvent> force_capture(
        const std::vector<Detection>& dets,
        double ts,
        double infer_ms,
        const std::vector<uint8_t>& clean_jpeg_bytes) {
        if (dets.empty()) return std::nullopt;
        std::lock_guard<std::mutex> lk(mu_);

        std::unordered_set<std::string> watch_set(params_.watch.begin(), params_.watch.end());
        std::vector<Detection> in_scope;
        for (const auto& d : dets) {
            if (watch_set.count(d.label) && in_zone(d.box, params_.zone)) {
                in_scope.push_back(d);
            }
        }
        const auto& pool = in_scope.empty() ? dets : in_scope;
        auto best_it = std::max_element(pool.begin(), pool.end(), [](const Detection& a, const Detection& b) {
            return a.conf < b.conf;
        });
        int count = 0;
        for (const auto& d : pool) {
            if (d.label == best_it->label) ++count;
        }
        if (!present_.count(best_it->label)) {
            present_[best_it->label] = ts;
        }
        hit_counts_[best_it->label] = 0;
        miss_counts_[best_it->label] = 0;
        return build_enter_event(*best_it, count, ts, infer_ms, clean_jpeg_bytes);
    }

    bool mark_offline() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!online_) return false;
        online_ = false;
        frame_times_.clear();
        return true;
    }

    bool should_publish_frame(double max_fps = 10.0) {
        using namespace std::chrono;
        double now = duration<double>(steady_clock::now().time_since_epoch()).count();
        double min_interval = 1.0 / std::max(1.0, max_fps);
        std::lock_guard<std::mutex> lk(mu_);
        if ((now - last_frame_pub_mono_) >= min_interval) {
            last_frame_pub_mono_ = now;
            return true;
        }
        return false;
    }

    std::string build_status_json(const std::string& model_name, double temp, double now_ts) const {
        std::lock_guard<std::mutex> lk(mu_);
        double fps = 0.0;
        if (online_ && frame_times_.size() >= 2) {
            double span = frame_times_.back() - frame_times_.front();
            if (span > 0.0) fps = static_cast<double>(frame_times_.size() - 1) / span;
        }
        double avg_infer = 0.0;
        if (!infer_times_ms_.empty()) {
            for (double v : infer_times_ms_) avg_infer += v;
            avg_infer /= static_cast<double>(infer_times_ms_.size());
        }
        std::vector<std::string> present_list;
        for (const auto& kv : present_) present_list.push_back(kv.first);

        std::ostringstream oss;
        oss << "{"
            << "\"schema_version\":" << json_quote(SCHEMA_VERSION) << ","
            << "\"cam\":" << json_quote(cam_) << ","
            << "\"online\":" << (online_ ? "true" : "false") << ","
            << "\"fps\":" << fmt_fixed(fps, 1) << ","
            << "\"infer_ms\":" << fmt_fixed(avg_infer, 1) << ","
            << "\"conf\":" << fmt_fixed(params_.conf, 2) << ","
            << "\"watch\":" << json_string_array(params_.watch) << ","
            << "\"zone\":["
            << fmt_fixed(params_.zone[0], 3) << ","
            << fmt_fixed(params_.zone[1], 3) << ","
            << fmt_fixed(params_.zone[2], 3) << ","
            << fmt_fixed(params_.zone[3], 3) << "],"
            << "\"model\":" << json_quote(model_name) << ","
            << "\"present\":" << json_string_array(present_list) << ","
            << "\"temp\":" << fmt_fixed(temp, 1) << ","
            << "\"ts\":" << fmt_fixed(now_ts, 3)
            << "}";
        return oss.str();
    }

private:
    std::string cam_;
    mutable std::mutex mu_;
    CameraParams params_;
    bool online_ = false;
    std::map<std::string, double> present_;
    std::unordered_map<std::string, int> hit_counts_;
    std::unordered_map<std::string, int> miss_counts_;
    uint64_t event_seq_ = 0;
    std::deque<double> frame_times_;
    std::deque<double> infer_times_ms_;
    double last_frame_pub_mono_ = 0.0;

    std::string next_event_id(double ts) {
        ++event_seq_;
        unsigned int seq4 = static_cast<unsigned int>(((event_seq_ - 1) % 9999) + 1);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s-%lld-%04u",
                      cam_.c_str(), static_cast<long long>(ts), seq4);
        return std::string(buf);
    }

    EmittedEvent build_enter_event(const Detection& best, int count,
                                   double ts, double infer_ms,
                                   const std::vector<uint8_t>& clean_jpeg_bytes) {
        int conf_pct = static_cast<int>(best.conf * 100.0f + 0.5f);
        std::string eid = next_event_id(ts) + "_" + best.label + "_" + std::to_string(conf_pct) + "pct";
        std::string filename = eid + ".jpg";
        std::string b64 = base64_encode(clean_jpeg_bytes.data(), clean_jpeg_bytes.size());

        std::ostringstream oss;
        oss << "{"
            << "\"schema_version\":" << json_quote(SCHEMA_VERSION) << ","
            << "\"id\":" << json_quote(eid) << ","
            << "\"filename\":" << json_quote(filename) << ","
            << "\"cam\":" << json_quote(cam_) << ","
            << "\"kind\":\"enter\","
            << "\"cls_id\":" << best.cls_id << ","
            << "\"label\":" << json_quote(best.label) << ","
            << "\"conf\":" << fmt_fixed(best.conf, 3) << ","
            << "\"box\":["
            << fmt_fixed(best.box[0], 4) << ","
            << fmt_fixed(best.box[1], 4) << ","
            << fmt_fixed(best.box[2], 4) << ","
            << fmt_fixed(best.box[3], 4) << "],"
            << "\"count\":" << count << ","
            << "\"ts\":" << fmt_fixed(ts, 3) << ","
            << "\"infer_ms\":" << fmt_fixed(infer_ms, 1) << ","
            << "\"image\":" << json_quote(b64)
            << "}";
        return {std::move(eid), "enter", best.label, oss.str()};
    }

    EmittedEvent build_leave_event(const std::string& label, double enter_ts,
                                   double ts, double infer_ms) {
        std::string eid = next_event_id(ts);
        double dwell = std::max(0.0, ts - enter_ts);

        std::ostringstream oss;
        oss << "{"
            << "\"schema_version\":" << json_quote(SCHEMA_VERSION) << ","
            << "\"id\":" << json_quote(eid) << ","
            << "\"cam\":" << json_quote(cam_) << ","
            << "\"kind\":\"leave\","
            << "\"cls_id\":" << class_to_id(label) << ","
            << "\"label\":" << json_quote(label) << ","
            << "\"dwell\":" << fmt_fixed(dwell, 1) << ","
            << "\"ts\":" << fmt_fixed(ts, 3) << ","
            << "\"infer_ms\":" << fmt_fixed(infer_ms, 1)
            << "}";
        return {std::move(eid), "leave", label, oss.str()};
    }
};

}  // namespace aig
