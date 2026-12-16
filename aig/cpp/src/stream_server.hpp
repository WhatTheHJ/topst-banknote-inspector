#pragma once

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <optional>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json_util.hpp"

namespace aig {

inline constexpr uint32_t MAX_HEADER_LEN = 4096;
inline constexpr uint32_t MAX_JPEG_LEN = 2 * 1024 * 1024;

struct FrameSlot {
    std::string cam;
    int64_t seq = 0;
    double ts = 0.0;
    int w = 0;
    int h = 0;
    std::vector<uint8_t> jpeg_bytes;
    double recv_ts = 0.0;
};

inline double unix_now_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

class TcpStreamServer {
public:
    explicit TcpStreamServer(int port = 5000) : port_(port) {}

    ~TcpStreamServer() { stop(); }

    void start() {
        if (running_.load()) return;
        stop_flag_.store(false);

        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket() failed");
        }
        int yes = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port_));

        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind() failed on port " + std::to_string(port_));
        }
        if (::listen(listen_fd_, 8) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("listen() failed");
        }

        timeval tv{0, 500000};
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        running_.store(true);
        accept_thread_ = std::thread(&TcpStreamServer::accept_loop, this);
        std::fprintf(stderr, "[INFO] TCP binary stream server listening on 0.0.0.0:%d\n", port_);
    }

    void stop() {
        if (!running_.exchange(false)) return;
        stop_flag_.store(true);
        cv_.notify_all();

        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            for (int fd : client_fds_) {
                ::shutdown(fd, SHUT_RDWR);
                ::close(fd);
            }
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        for (auto& t : client_threads_) {
            if (t.joinable()) t.join();
        }
        client_threads_.clear();
    }

    std::optional<FrameSlot> pop_latest_frame(int timeout_ms = 200) {
        std::unique_lock<std::mutex> lk(mu_);
        auto has_ready = [this]() -> bool {
            if (stop_flag_.load()) return true;
            for (const auto& cam : rr_order_) {
                auto it = slots_.find(cam);
                if (it != slots_.end() && it->second.has_value()) return true;
            }
            return false;
        };

        if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), has_ready)) {
            return std::nullopt;
        }
        if (stop_flag_.load()) return std::nullopt;

        const size_t n = rr_order_.size();
        for (size_t offset = 0; offset < n; ++offset) {
            size_t idx = (rr_idx_ + offset) % n;
            const std::string& cam = rr_order_[idx];
            auto it = slots_.find(cam);
            if (it != slots_.end() && it->second.has_value()) {
                FrameSlot out = std::move(*it->second);
                it->second.reset();
                rr_idx_ = (idx + 1) % n;
                return out;
            }
        }
        return std::nullopt;
    }

    std::optional<double> get_last_recv_ts(const std::string& cam) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = last_recv_ts_.find(cam);
        if (it == last_recv_ts_.end()) return std::nullopt;
        return it->second;
    }

private:
    int port_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_flag_{false};
    std::thread accept_thread_;

    mutable std::mutex clients_mu_;
    std::unordered_set<int> client_fds_;
    std::vector<std::thread> client_threads_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::unordered_map<std::string, std::optional<FrameSlot>> slots_;
    std::unordered_map<std::string, double> last_recv_ts_;
    std::vector<std::string> rr_order_;
    size_t rr_idx_ = 0;

    static bool recv_exact(int fd, uint8_t* dst, size_t nbytes,
                           const std::atomic<bool>& stop_flag, bool allow_idle_timeout,
                           int max_mid_packet_timeouts = 5) {
        size_t got = 0;
        int timeouts = 0;
        while (got < nbytes) {
            if (stop_flag.load()) return false;
            ssize_t n = ::recv(fd, dst + got, nbytes - got, 0);
            if (n > 0) {
                got += static_cast<size_t>(n);
                timeouts = 0;
                continue;
            }
            if (n == 0) return false;
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (allow_idle_timeout && got == 0) {
                    continue;
                }
                if (++timeouts < max_mid_packet_timeouts) {
                    continue;
                }
            }
            return false;
        }
        return true;
    }

    void accept_loop() {
        while (!stop_flag_.load()) {
            sockaddr_in cli{};
            socklen_t len = sizeof(cli);
            int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
            if (fd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                break;
            }
            {
                std::lock_guard<std::mutex> lk(clients_mu_);
                client_fds_.insert(fd);
            }
            client_threads_.emplace_back(&TcpStreamServer::handle_client, this, fd, cli);
        }
    }

    void handle_client(int fd, sockaddr_in cli) {
        int yes = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
        int rcvbuf = 256 * 1024;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        timeval tv{1, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        char ip[INET_ADDRSTRLEN] = {0};
        ::inet_ntop(AF_INET, &cli.sin_addr, ip, sizeof(ip));
        int cport = ntohs(cli.sin_port);
        std::fprintf(stderr, "[INFO] Stream client connected: %s:%d\n", ip, cport);

        while (!stop_flag_.load()) {
            uint8_t prefix[8];
            if (!recv_exact(fd, prefix, 8, stop_flag_, true)) break;

            if (std::memcmp(prefix, "MNDT", 4) != 0) {
                std::fprintf(stderr, "[WARN] Invalid magic from %s:%d\n", ip, cport);
                break;
            }
            uint32_t hdr_len_be = 0;
            std::memcpy(&hdr_len_be, prefix + 4, 4);
            uint32_t hdr_len = ntohl(hdr_len_be);
            if (hdr_len == 0 || hdr_len > MAX_HEADER_LEN) {
                std::fprintf(stderr, "[WARN] Invalid header_len=%u from %s:%d\n", hdr_len, ip, cport);
                break;
            }

            std::string hdr_str(hdr_len, '\0');
            if (!recv_exact(fd, reinterpret_cast<uint8_t*>(&hdr_str[0]), hdr_len, stop_flag_, false)) break;

            std::string cam;
            int64_t seq = 0;
            double ts = 0.0;
            int w = 0, h = 0;
            uint32_t jpeg_len = 0;
            try {
                JsonValue hdr = parse_json(hdr_str);
                cam = hdr.get_string("cam");
                seq = hdr.get_int64("seq", -1);
                ts = hdr.get_double("ts", 0.0);
                w = hdr.get_int("w", 0);
                h = hdr.get_int("h", 0);
                int64_t jl = hdr.get_int64("jpeg_len", 0);
                if (cam.empty() || w <= 0 || h <= 0 || jl <= 0 || jl > MAX_JPEG_LEN) {
                    std::fprintf(stderr, "[WARN] Invalid header fields from %s:%d\n", ip, cport);
                    break;
                }
                jpeg_len = static_cast<uint32_t>(jl);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[WARN] Bad JSON header from %s:%d: %s\n", ip, cport, ex.what());
                break;
            }

            std::vector<uint8_t> jpeg_bytes(jpeg_len);
            if (!recv_exact(fd, jpeg_bytes.data(), jpeg_len, stop_flag_, false)) break;

            FrameSlot slot;
            slot.cam = cam;
            slot.seq = seq;
            slot.ts = ts;
            slot.w = w;
            slot.h = h;
            slot.jpeg_bytes = std::move(jpeg_bytes);
            slot.recv_ts = unix_now_sec();

            {
                std::lock_guard<std::mutex> lk(mu_);
                slots_[cam] = std::move(slot);
                last_recv_ts_[cam] = unix_now_sec();
                if (std::find(rr_order_.begin(), rr_order_.end(), cam) == rr_order_.end()) {
                    rr_order_.push_back(cam);
                }
                cv_.notify_all();
            }
        }

        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            client_fds_.erase(fd);
        }
        ::close(fd);
        std::fprintf(stderr, "[INFO] Stream client disconnected: %s:%d\n", ip, cport);
    }
};

}  // namespace aig
