#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include "../third_party/stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb/stb_image_write.h"

namespace aig {

struct Detection {
    int cls_id = 0;
    std::string label;
    float conf = 0.0f;
    std::array<float, 4> box = {0.0f, 0.0f, 0.0f, 0.0f};  // normalized [x1, y1, x2, y2]
};

inline bool decode_jpeg_rgb(const uint8_t* jpeg_data, size_t jpeg_len,
                            std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    int ch = 0;
    uint8_t* ptr = stbi_load_from_memory(
        jpeg_data, static_cast<int>(jpeg_len), &out_w, &out_h, &ch, 3);
    if (!ptr || out_w <= 0 || out_h <= 0) {
        if (ptr) stbi_image_free(ptr);
        return false;
    }
    out_rgb.assign(ptr, ptr + static_cast<size_t>(out_w) * out_h * 3);
    stbi_image_free(ptr);
    return true;
}

inline void resize_rgb_bilinear(const uint8_t* src, int src_w, int src_h,
                                uint8_t* dst, int dst_w, int dst_h, int dst_stride_bytes,
                                bool swap_rb = false) {
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        fy = std::max(0.0f, std::min(fy, static_cast<float>(src_h - 1)));
        int y0 = static_cast<int>(fy);
        int y1 = std::min(y0 + 1, src_h - 1);
        float wy1 = fy - static_cast<float>(y0);
        float wy0 = 1.0f - wy1;

        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_w * 3;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_w * 3;
        uint8_t* out_row = dst + static_cast<size_t>(dy) * dst_stride_bytes;

        for (int dx = 0; dx < dst_w; ++dx) {
            float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            fx = std::max(0.0f, std::min(fx, static_cast<float>(src_w - 1)));
            int x0 = static_cast<int>(fx);
            int x1 = std::min(x0 + 1, src_w - 1);
            float wx1 = fx - static_cast<float>(x0);
            float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;

            for (int c = 0; c < 3; ++c) {
                float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                int out_c = swap_rb ? (2 - c) : c;
                out_row[dx * 3 + out_c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, v + 0.5f)));
            }
        }
    }
}

inline void letterbox_rgb24(const uint8_t* src_rgb, int orig_w, int orig_h,
                            uint8_t* dst_rgb, int dst_w, int dst_h, int aligned_dst_w,
                            uint8_t pad_val = 114, bool swap_rb = false) {
    const int dst_stride = aligned_dst_w * 3;
    std::memset(dst_rgb, pad_val, static_cast<size_t>(dst_stride) * dst_h);

    const float r = std::min(static_cast<float>(dst_w) / orig_w,
                             static_cast<float>(dst_h) / orig_h);
    const int new_w = static_cast<int>(std::round(orig_w * r));
    const int new_h = static_cast<int>(std::round(orig_h * r));
    const int left = (dst_w - new_w) / 2;
    const int top = (dst_h - new_h) / 2;

    uint8_t* roi_dst = dst_rgb + static_cast<size_t>(top) * dst_stride + static_cast<size_t>(left) * 3;
    resize_rgb_bilinear(src_rgb, orig_w, orig_h, roi_dst, new_w, new_h, dst_stride, swap_rb);
}

inline std::array<float, 4> unletterbox_box(float bx1, float by1, float bx2, float by2,
                                            int orig_w, int orig_h, int imgsz) {
    const double r = std::min(static_cast<double>(imgsz) / orig_w,
                              static_cast<double>(imgsz) / orig_h);
    const double pad_x = (imgsz - std::round(orig_w * r)) / 2.0;
    const double pad_y = (imgsz - std::round(orig_h * r)) / 2.0;
    const double denom_x = r * orig_w;
    const double denom_y = r * orig_h;

    auto clip01 = [](double v) -> double {
        return std::max(0.0, std::min(1.0, v));
    };
    auto round4 = [](double v) -> float {
        return static_cast<float>(std::round(v * 10000.0) / 10000.0);
    };

    double x1 = clip01((bx1 - pad_x) / denom_x);
    double y1 = clip01((by1 - pad_y) / denom_y);
    double x2 = clip01((bx2 - pad_x) / denom_x);
    double y2 = clip01((by2 - pad_y) / denom_y);
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);
    return {round4(x1), round4(y1), round4(x2), round4(y2)};
}

namespace detail {

inline void set_px(std::vector<uint8_t>& rgb, int w, int h, int x, int y,
                   uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    size_t idx = (static_cast<size_t>(y) * w + x) * 3;
    rgb[idx + 0] = r;
    rgb[idx + 1] = g;
    rgb[idx + 2] = b;
}

inline void draw_rect(std::vector<uint8_t>& rgb, int w, int h,
                      int x1, int y1, int x2, int y2, int thickness,
                      uint8_t r, uint8_t g, uint8_t b) {
    x1 = std::max(0, std::min(w - 1, x1));
    x2 = std::max(0, std::min(w - 1, x2));
    y1 = std::max(0, std::min(h - 1, y1));
    y2 = std::max(0, std::min(h - 1, y2));
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            set_px(rgb, w, h, x, y1 + t, r, g, b);
            set_px(rgb, w, h, x, y2 - t, r, g, b);
        }
        for (int y = y1; y <= y2; ++y) {
            set_px(rgb, w, h, x1 + t, y, r, g, b);
            set_px(rgb, w, h, x2 - t, y, r, g, b);
        }
    }
}

inline const uint8_t* glyph_5x7(char c) {
    static const uint8_t kSpace[5] = {0, 0, 0, 0, 0};
    static const uint8_t kDot[5]   = {0x00, 0x60, 0x60, 0x00, 0x00};
    static const uint8_t kDash[5]  = {0x08, 0x08, 0x08, 0x08, 0x08};
    static const uint8_t kUnder[5] = {0x40, 0x40, 0x40, 0x40, 0x40};
    static const uint8_t kDigits[10][5] = {
        {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00},
        {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31},
        {0x18, 0x14, 0x12, 0x7F, 0x10}, {0x27, 0x45, 0x45, 0x45, 0x39},
        {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03},
        {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E},
    };
    static const uint8_t kF[5] = {0x7F, 0x09, 0x09, 0x09, 0x01};
    static const uint8_t kB[5] = {0x7F, 0x49, 0x49, 0x49, 0x36};
    static const uint8_t kA[5] = {0x7E, 0x11, 0x11, 0x11, 0x7E};
    static const uint8_t kI[5] = {0x00, 0x41, 0x7F, 0x41, 0x00};
    static const uint8_t kG[5] = {0x3E, 0x41, 0x49, 0x49, 0x7A};
    static const uint8_t kM[5] = {0x7F, 0x02, 0x0C, 0x02, 0x7F};
    static const uint8_t kS[5] = {0x46, 0x49, 0x49, 0x49, 0x31};
    static const uint8_t kPct[5] = {0x23, 0x13, 0x08, 0x64, 0x62};

    if (c >= '0' && c <= '9') return kDigits[c - '0'];
    switch (c) {
        case '.': return kDot;
        case '-': return kDash;
        case '_': return kUnder;
        case '%': return kPct;
        case 'F': return kF;
        case 'B': return kB;
        case 'A': return kA;
        case 'I': return kI;
        case 'G': return kG;
        case 'm': case 'M': return kM;
        case 's': case 'S': return kS;
        default: return kSpace;
    }
}

inline void draw_text(std::vector<uint8_t>& rgb, int w, int h,
                      int x, int y, const std::string& text,
                      uint8_t r, uint8_t g, uint8_t b, int scale = 2) {
    int cursor = x;
    for (char ch : text) {
        const uint8_t* col = glyph_5x7(ch);
        for (int cx = 0; cx < 5; ++cx) {
            uint8_t bits = col[cx];
            for (int cy = 0; cy < 7; ++cy) {
                if (bits & (1 << cy)) {
                    for (int sy = 0; sy < scale; ++sy) {
                        for (int sx = 0; sx < scale; ++sx) {
                            set_px(rgb, w, h, cursor + cx * scale + sx, y + cy * scale + sy, r, g, b);
                        }
                    }
                }
            }
        }
        cursor += 6 * scale;
    }
}

inline void stb_write_cb(void* ctx, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(ctx);
    const auto* bytes = static_cast<const uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

}  // namespace detail

inline std::vector<uint8_t> render_overlay_jpeg(
    const uint8_t* src_rgb, int orig_w, int orig_h,
    const std::vector<Detection>& dets,
    const std::array<float, 4>& zone,
    double infer_ms,
    int out_w = 480, int out_h = 360, int quality = 60) {
    std::vector<uint8_t> canvas(static_cast<size_t>(out_w) * out_h * 3);
    resize_rgb_bilinear(src_rgb, orig_w, orig_h, canvas.data(), out_w, out_h, out_w * 3);

    // Yellow zone box
    int zx1 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, zone[0])) * (out_w - 1)));
    int zy1 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, zone[1])) * (out_h - 1)));
    int zx2 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, zone[2])) * (out_w - 1)));
    int zy2 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, zone[3])) * (out_h - 1)));
    detail::draw_rect(canvas, out_w, out_h, zx1, zy1, zx2, zy2, 1, 255, 220, 0);

    // Green detection boxes + label
    for (const auto& d : dets) {
        int x1 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, d.box[0])) * out_w));
        int y1 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, d.box[1])) * out_h));
        int x2 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, d.box[2])) * out_w));
        int y2 = static_cast<int>(std::round(std::max(0.0f, std::min(1.0f, d.box[3])) * out_h));
        detail::draw_rect(canvas, out_w, out_h, x1, y1, x2, y2, 2, 0, 220, 0);

        char text[48];
        int pct = static_cast<int>(d.conf * 100.0f + 0.5f);
        std::snprintf(text, sizeof(text), "%s %d%%", d.label.c_str(), pct);
        int ty = std::max(4, y1 - 16);
        detail::draw_text(canvas, out_w, out_h, x1 + 1, ty + 1, text, 0, 0, 0, 2);
        detail::draw_text(canvas, out_w, out_h, x1, ty, text, 0, 255, 0, 2);
    }

    char badge[48];
    std::snprintf(badge, sizeof(badge), "AI-G %.1fms", infer_ms);
    detail::draw_text(canvas, out_w, out_h, 9, 9, badge, 0, 0, 0, 2);
    detail::draw_text(canvas, out_w, out_h, 8, 8, badge, 255, 255, 255, 2);

    std::vector<uint8_t> out_jpeg;
    out_jpeg.reserve(32 * 1024);
    stbi_write_jpg_to_func(detail::stb_write_cb, &out_jpeg, out_w, out_h, 3, canvas.data(), quality);
    return out_jpeg;
}

}  // namespace aig
