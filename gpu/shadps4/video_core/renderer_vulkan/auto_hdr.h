// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include "common/types.h"

namespace Vulkan::AutoHdr {

enum class Mode : u32 {
    Sdr = 0,
    NativeHdr = 1,
    AutoHdr = 2,
};

struct Rgb {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

constexpr float DefaultPaperWhiteNits = 200.0f;
constexpr float MinPaperWhiteNits = 80.0f;
constexpr float MaxPaperWhiteNits = 500.0f;
constexpr float DefaultPeakNits = 1000.0f;
constexpr float MaxPeakNits = 10000.0f;
constexpr float HighlightKnee = 0.5f;
constexpr float PqMaxNits = 10000.0f;

struct Config {
    bool enabled = false;
    float paper_white_nits = DefaultPaperWhiteNits;
    float peak_nits = DefaultPeakNits;
};

inline float SanitizeUnit(float value) {
    if (std::isnan(value) || value <= 0.0f) {
        return 0.0f;
    }
    if (value >= 1.0f) {
        return 1.0f;
    }
    return value;
}

inline float ClampPaperWhiteNits(float nits) {
    if (!std::isfinite(nits) || nits <= 0.0f) {
        return DefaultPaperWhiteNits;
    }
    return std::clamp(nits, MinPaperWhiteNits, MaxPaperWhiteNits);
}

inline float ClampPeakNits(float peak_nits, float paper_white_nits) {
    const float safe_paper_white = ClampPaperWhiteNits(paper_white_nits);
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0f) {
        return std::max(DefaultPeakNits, safe_paper_white);
    }
    return std::clamp(peak_nits, safe_paper_white, MaxPeakNits);
}

inline float SrgbToLinear(float srgb) {
    constexpr float cutoff = 0.0031308f;
    constexpr float a = 1.055f;
    constexpr float b = 0.055f;
    constexpr float d = 12.92f;
    const float x = SanitizeUnit(srgb);
    if (x < d * cutoff) {
        return x / d;
    }
    return std::pow((x + b) / a, 2.4f);
}

inline Rgb SrgbToLinear(Rgb srgb) {
    return {SrgbToLinear(srgb.r), SrgbToLinear(srgb.g), SrgbToLinear(srgb.b)};
}

inline Rgb ApplyGameGamma(Rgb linear, float gamma) {
    const Rgb clamped{SanitizeUnit(linear.r), SanitizeUnit(linear.g), SanitizeUnit(linear.b)};
    if (!std::isfinite(gamma) || std::fabs(gamma - 1.0f) < 1e-6f) {
        return clamped;
    }
    const float exponent = 2.4f / (3.4f - std::clamp(gamma, 0.1f, 2.0f));
    const auto adjust = [exponent](float c) {
        return c > 0.0f ? std::pow(c, exponent) : 0.0f;
    };
    return {adjust(clamped.r), adjust(clamped.g), adjust(clamped.b)};
}

inline Rgb ExpandSdrLinearToNits(Rgb linear_bt709, float paper_white_nits, float peak_nits) {
    const float safe_paper_white = ClampPaperWhiteNits(paper_white_nits);
    const float safe_peak = ClampPeakNits(peak_nits, safe_paper_white);
    const float r = SanitizeUnit(linear_bt709.r);
    const float g = SanitizeUnit(linear_bt709.g);
    const float b = SanitizeUnit(linear_bt709.b);
    const float max_channel = std::max({r, g, b});
    if (max_channel <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }

    float target_nits = max_channel * safe_paper_white;
    if (max_channel > HighlightKnee) {
        const float highlight_progress = (max_channel - HighlightKnee) / (1.0f - HighlightKnee);
        target_nits += (safe_peak - safe_paper_white) * highlight_progress * highlight_progress;
    }
    const float gain = target_nits / max_channel;
    return {r * gain, g * gain, b * gain};
}

inline Rgb Bt709ToBt2020(Rgb bt709) {
    return {
        0.6274039f * bt709.r + 0.3292830f * bt709.g + 0.0433131f * bt709.b,
        0.0690973f * bt709.r + 0.9195404f * bt709.g + 0.0113623f * bt709.b,
        0.0163914f * bt709.r + 0.0880133f * bt709.g + 0.8955953f * bt709.b,
    };
}

inline float NitsToPq(float nits) {
    if (std::isnan(nits) || nits <= 0.0f) {
        return 0.0f;
    }
    if (nits >= PqMaxNits) {
        return 1.0f;
    }
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;
    const float normalized = nits / PqMaxNits;
    const float lm1 = std::pow(normalized, m1);
    const float pq = std::pow((c1 + c2 * lm1) / (1.0f + c3 * lm1), m2);
    return SanitizeUnit(pq);
}

inline Rgb NitsToPq(Rgb nits) {
    return {NitsToPq(nits.r), NitsToPq(nits.g), NitsToPq(nits.b)};
}

inline Rgb EncodeSdrLinearToPq(Rgb linear_bt709, float paper_white_nits, float peak_nits,
                               float gamma = 1.0f) {
    const Rgb graded = ApplyGameGamma(linear_bt709, gamma);
    const Rgb expanded_bt709_nits = ExpandSdrLinearToNits(graded, paper_white_nits, peak_nits);
    const Rgb bt2020_nits = Bt709ToBt2020(expanded_bt709_nits);
    return NitsToPq(bt2020_nits);
}

inline Rgb EncodeSdrToPq(Rgb srgb_bt709, float paper_white_nits, float peak_nits,
                         float gamma = 1.0f) {
    return EncodeSdrLinearToPq(SrgbToLinear(srgb_bt709), paper_white_nits, peak_nits, gamma);
}

inline bool EqualsIgnoreCase(std::string_view lhs, std::string_view rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const auto a = static_cast<unsigned char>(lhs[i]);
        const auto b = static_cast<unsigned char>(rhs[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

inline bool ParseFlag(const char* raw_value, bool fallback = false) {
    if (!raw_value || !*raw_value) {
        return fallback;
    }
    const std::string_view value{raw_value};
    if (EqualsIgnoreCase(value, "1") || EqualsIgnoreCase(value, "true") ||
        EqualsIgnoreCase(value, "yes") || EqualsIgnoreCase(value, "on") ||
        EqualsIgnoreCase(value, "y") || EqualsIgnoreCase(value, "t")) {
        return true;
    }
    if (EqualsIgnoreCase(value, "0") || EqualsIgnoreCase(value, "false") ||
        EqualsIgnoreCase(value, "no") || EqualsIgnoreCase(value, "off") ||
        EqualsIgnoreCase(value, "n") || EqualsIgnoreCase(value, "f")) {
        return false;
    }
    return fallback;
}

inline float ParseNits(const char* raw_value, float fallback, float min_nits, float max_nits) {
    if (!raw_value || !*raw_value) {
        return std::clamp(fallback, min_nits, max_nits);
    }
    char* end = nullptr;
    const float parsed = std::strtof(raw_value, &end);
    if (end == raw_value || !std::isfinite(parsed) || parsed <= 0.0f) {
        return std::clamp(fallback, min_nits, max_nits);
    }
    while (*end && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0') {
        return std::clamp(fallback, min_nits, max_nits);
    }
    return std::clamp(parsed, min_nits, max_nits);
}

inline Config ParseConfig(const char* hdr_env, const char* paper_white_env, const char* peak_env) {
    Config config{};
    config.enabled = ParseFlag(hdr_env, false);
    config.paper_white_nits =
        ParseNits(paper_white_env, DefaultPaperWhiteNits, MinPaperWhiteNits, MaxPaperWhiteNits);
    config.peak_nits = ParseNits(peak_env, std::max(DefaultPeakNits, config.paper_white_nits),
                                 config.paper_white_nits, MaxPeakNits);
    return config;
}

inline Config ConfigFromEnvironment() {
    return ParseConfig(std::getenv("GOW3_HDR"), std::getenv("GOW3_HDR_PAPER_WHITE_NITS"),
                       std::getenv("GOW3_HDR_PEAK_NITS"));
}

inline Mode ResolveMode(bool hdr_allowed, bool surface_supports_hdr10,
                        bool guest_requests_native_hdr) {
    if (!hdr_allowed || !surface_supports_hdr10) {
        return Mode::Sdr;
    }
    return guest_requests_native_hdr ? Mode::NativeHdr : Mode::AutoHdr;
}

inline bool RequiresHdrSwapchain(Mode mode) {
    return mode != Mode::Sdr;
}

} // namespace Vulkan::AutoHdr
