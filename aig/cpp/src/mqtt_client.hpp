#pragma once

#include <cstdio>
#include <dlfcn.h>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "json_util.hpp"

namespace aig {

struct mosquitto;

struct mosquitto_message_c {
    int mid;
    char* topic;
    void* payload;
    int payloadlen;
    int qos;
    bool retain;
};

class MqttClient {
public:
    using CmdCallback = std::function<void(const JsonValue&)>;

    MqttClient(std::string team, std::string host, int port, bool dry_run, CmdCallback on_cmd)
        : team_(std::move(team)),
          host_(std::move(host)),
          port_(port),
          dry_run_(dry_run),
          on_cmd_(std::move(on_cmd)) {
        if (!dry_run_) {
            load_library();
            fn_lib_init_();
            std::string cid = team_ + "-aig";
            mosq_ = fn_new_(cid.c_str(), true, this);
            if (!mosq_) {
                throw std::runtime_error("mosquitto_new failed");
            }
            std::string lwt_topic = team_ + "/aig/status";
            std::string lwt_payload =
                std::string("{\"schema_version\":\"") + SCHEMA_VERSION + "\",\"online\":false}";
            fn_will_set_(mosq_, lwt_topic.c_str(), static_cast<int>(lwt_payload.size()),
                         lwt_payload.data(), 1, true);
            fn_reconnect_delay_set_(mosq_, 1, 5, false);
            fn_connect_cb_set_(mosq_, &MqttClient::on_connect_trampoline);
            fn_disconnect_cb_set_(mosq_, &MqttClient::on_disconnect_trampoline);
            fn_message_cb_set_(mosq_, &MqttClient::on_message_trampoline);
        }
    }

    ~MqttClient() { stop(); }

    void connect() {
        if (dry_run_) {
            std::fprintf(stderr, "[INFO] MQTT dry-run mode enabled (--no-mqtt)\n");
            return;
        }
        int rc = fn_connect_async_(mosq_, host_.c_str(), port_, 10);
        if (rc != 0) {
            std::fprintf(stderr, "[WARN] mosquitto_connect_async rc=%d (%s); will retry\n",
                         rc, fn_strerror_(rc));
        }
        fn_loop_start_(mosq_);
    }

    void stop() {
        if (dry_run_) return;
        if (mosq_) {
            std::string offline =
                std::string("{\"schema_version\":\"") + SCHEMA_VERSION + "\",\"online\":false}";
            publish_text(team_ + "/aig/status", offline, 1, true);
            fn_disconnect_(mosq_);
            fn_loop_stop_(mosq_, true);
            fn_destroy_(mosq_);
            mosq_ = nullptr;
        }
        if (fn_lib_cleanup_) fn_lib_cleanup_();
        if (dl_mosq_) { dlclose(dl_mosq_); dl_mosq_ = nullptr; }
        if (dl_ssl_) { dlclose(dl_ssl_); dl_ssl_ = nullptr; }
        if (dl_crypto_) { dlclose(dl_crypto_); dl_crypto_ = nullptr; }
    }

    void publish_aig_status(const std::string& json) {
        publish_text(team_ + "/aig/status", json, 1, true);
    }

    void publish_cam_status(const std::string& cam, const std::string& json) {
        publish_text(team_ + "/" + cam + "/status", json, 1, true);
    }

    void publish_frame(const std::string& cam, const std::vector<uint8_t>& jpeg) {
        if (dry_run_ || !mosq_ || jpeg.empty()) return;
        std::string topic = team_ + "/" + cam + "/frame";
        fn_publish_(mosq_, nullptr, topic.c_str(), static_cast<int>(jpeg.size()), jpeg.data(), 0, false);
    }

    void publish_det(const std::string& cam, const std::string& json) {
        publish_text(team_ + "/" + cam + "/det", json, 0, false);
    }

    void publish_event(const std::string& cam, const std::string& json,
                       const std::string& kind, const std::string& id, const std::string& label) {
        if (dry_run_) {
            std::fprintf(stderr, "[DRY-RUN event] cam=%s kind=%s label=%s id=%s\n",
                         cam.c_str(), kind.c_str(), label.c_str(), id.c_str());
            return;
        }
        publish_text(team_ + "/" + cam + "/event", json, 1, false);
    }

private:
    std::string team_;
    std::string host_;
    int port_;
    bool dry_run_;
    CmdCallback on_cmd_;

    void* dl_crypto_ = nullptr;
    void* dl_ssl_ = nullptr;
    void* dl_mosq_ = nullptr;
    mosquitto* mosq_ = nullptr;

    int (*fn_lib_init_)() = nullptr;
    int (*fn_lib_cleanup_)() = nullptr;
    mosquitto* (*fn_new_)(const char*, bool, void*) = nullptr;
    void (*fn_destroy_)(mosquitto*) = nullptr;
    int (*fn_will_set_)(mosquitto*, const char*, int, const void*, int, bool) = nullptr;
    int (*fn_reconnect_delay_set_)(mosquitto*, unsigned int, unsigned int, bool) = nullptr;
    void (*fn_connect_cb_set_)(mosquitto*, void (*)(mosquitto*, void*, int)) = nullptr;
    void (*fn_disconnect_cb_set_)(mosquitto*, void (*)(mosquitto*, void*, int)) = nullptr;
    void (*fn_message_cb_set_)(mosquitto*, void (*)(mosquitto*, void*, const mosquitto_message_c*)) = nullptr;
    int (*fn_connect_async_)(mosquitto*, const char*, int, int) = nullptr;
    int (*fn_loop_start_)(mosquitto*) = nullptr;
    int (*fn_loop_stop_)(mosquitto*, bool) = nullptr;
    int (*fn_disconnect_)(mosquitto*) = nullptr;
    int (*fn_publish_)(mosquitto*, int*, const char*, int, const void*, int, bool) = nullptr;
    int (*fn_subscribe_)(mosquitto*, int*, const char*, int) = nullptr;
    const char* (*fn_strerror_)(int) = nullptr;

    template <typename Fn>
    void load_sym(Fn& out, const char* name) {
        out = reinterpret_cast<Fn>(dlsym(dl_mosq_, name));
        if (!out) {
            throw std::runtime_error(std::string("Missing symbol in libmosquitto.so.1: ") + name);
        }
    }

    void load_library() {
        // Preload OpenSSL 3 from /opt/mqtt when not in LD_LIBRARY_PATH
        dl_crypto_ = dlopen("/opt/mqtt/libcrypto.so.3", RTLD_NOW | RTLD_GLOBAL);
        dl_ssl_ = dlopen("/opt/mqtt/libssl.so.3", RTLD_NOW | RTLD_GLOBAL);

        dl_mosq_ = dlopen("/opt/mqtt/libmosquitto.so.1", RTLD_NOW);
        if (!dl_mosq_) dl_mosq_ = dlopen("libmosquitto.so.1", RTLD_NOW);
        if (!dl_mosq_) {
            const char* err = dlerror();
            throw std::runtime_error(std::string("Failed to load libmosquitto.so.1: ") + (err ? err : "unknown"));
        }

        load_sym(fn_lib_init_, "mosquitto_lib_init");
        load_sym(fn_lib_cleanup_, "mosquitto_lib_cleanup");
        load_sym(fn_new_, "mosquitto_new");
        load_sym(fn_destroy_, "mosquitto_destroy");
        load_sym(fn_will_set_, "mosquitto_will_set");
        load_sym(fn_reconnect_delay_set_, "mosquitto_reconnect_delay_set");
        load_sym(fn_connect_cb_set_, "mosquitto_connect_callback_set");
        load_sym(fn_disconnect_cb_set_, "mosquitto_disconnect_callback_set");
        load_sym(fn_message_cb_set_, "mosquitto_message_callback_set");
        load_sym(fn_connect_async_, "mosquitto_connect_async");
        load_sym(fn_loop_start_, "mosquitto_loop_start");
        load_sym(fn_loop_stop_, "mosquitto_loop_stop");
        load_sym(fn_disconnect_, "mosquitto_disconnect");
        load_sym(fn_publish_, "mosquitto_publish");
        load_sym(fn_subscribe_, "mosquitto_subscribe");
        load_sym(fn_strerror_, "mosquitto_strerror");
    }

    void publish_text(const std::string& topic, const std::string& text, int qos, bool retain) {
        if (dry_run_ || !mosq_) return;
        fn_publish_(mosq_, nullptr, topic.c_str(), static_cast<int>(text.size()), text.data(), qos, retain);
    }

    static void on_connect_trampoline(mosquitto* /*m*/, void* obj, int rc) {
        auto* self = static_cast<MqttClient*>(obj);
        if (rc == 0) {
            std::string cmd_topic = self->team_ + "/aig/cmd";
            self->fn_subscribe_(self->mosq_, nullptr, cmd_topic.c_str(), 1);
            std::fprintf(stderr, "[INFO] Connected to MQTT %s:%d, subscribed to %s\n",
                         self->host_.c_str(), self->port_, cmd_topic.c_str());
        } else {
            std::fprintf(stderr, "[WARN] MQTT connect failed rc=%d (%s)\n", rc, self->fn_strerror_(rc));
        }
    }

    static void on_disconnect_trampoline(mosquitto* /*m*/, void* obj, int rc) {
        auto* self = static_cast<MqttClient*>(obj);
        std::fprintf(stderr, "[WARN] Disconnected from MQTT %s:%d (rc=%d); auto-reconnect active\n",
                     self->host_.c_str(), self->port_, rc);
    }

    static void on_message_trampoline(mosquitto* /*m*/, void* obj, const mosquitto_message_c* msg) {
        auto* self = static_cast<MqttClient*>(obj);
        if (!self->on_cmd_ || !msg || !msg->payload || msg->payloadlen <= 0) return;
        std::string raw(static_cast<const char*>(msg->payload), static_cast<size_t>(msg->payloadlen));
        try {
            JsonValue parsed = parse_json(raw);
            if (parsed.is_object()) self->on_cmd_(parsed);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[WARN] Malformed cmd JSON: %s\n", ex.what());
        }
    }
};

}  // namespace aig
