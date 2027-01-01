// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#version 450

layout (location = 0) in vec2 uv;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D texSampler;

layout (push_constant) uniform settings {
    float gamma;
    uint hdr;
    bool srgb_input;
    float rcas_attenuation;
    vec4 picture; // gow3: x0, y0, x1, y1 of the part shown; the rest is black (cutscene bars)
    float paper_white_nits;
    float peak_nits;
} pp;

#ifdef FUSED_RCAS
#extension GL_GOOGLE_include_directive : require
#define A_GPU 1
#define A_GLSL 1
#define A_HALF
#include "fsr/ffx_a.h"
#define FSR_RCAS_H
AH4 FsrRcasLoadH(ASW2 p) {
    return AH4(texelFetch(texSampler, ASU2(p), 0));
}
void FsrRcasInputH(inout AH1 r, inout AH1 g, inout AH1 b) {}
#include "fsr/ffx_fsr1.h"
#endif

const uint HDR_MODE_SDR = 0u;
const uint HDR_MODE_NATIVE = 1u;
const uint HDR_MODE_AUTO = 2u;

const float cutoff = 0.0031308, a = 1.055, b = 0.055, d = 12.92;
vec3 gamma(vec3 rgb) {
    return mix(
        a * pow(rgb, vec3(1.0 / (2.4 + 1.0 - pp.gamma))) - b,
        d * rgb / pp.gamma,
        lessThan(rgb, vec3(cutoff))
    );
}

// Exact inverse of gamma() at unit gamma, for buffers that are sRGB encoded but must be sampled
// through a UNORM view because Vulkan has no sRGB variant of the 10-bit format.
vec3 degamma(vec3 rgb) {
    return mix(
        pow(max(rgb + b, 0.0) / a, vec3(2.4)),
        rgb / d,
        lessThan(rgb, vec3(d * cutoff))
    );
}

vec3 sanitizeUnit(vec3 v) {
    vec3 non_nan = mix(vec3(0.0), v, equal(v, v));
    return clamp(non_nan, vec3(0.0), vec3(1.0));
}

vec3 applyGameGamma(vec3 linear_rgb, float game_gamma) {
    if (!(game_gamma == game_gamma) || abs(game_gamma - 1.0) < 1e-6) {
        return linear_rgb;
    }
    float exponent = 2.4 / (3.4 - clamp(game_gamma, 0.1, 2.0));
    vec3 safe = max(linear_rgb, vec3(1e-12));
    return mix(vec3(0.0), pow(safe, vec3(exponent)), greaterThan(linear_rgb, vec3(0.0)));
}

vec3 expandSdrLinearToNits(vec3 linear_bt709, float paper_white_nits, float peak_nits) {
    float safe_paper_white = (paper_white_nits == paper_white_nits && paper_white_nits > 0.0)
        ? clamp(paper_white_nits, 80.0, 500.0)
        : 200.0;
    float safe_peak = (peak_nits == peak_nits && peak_nits > 0.0)
        ? clamp(peak_nits, safe_paper_white, 10000.0)
        : max(1000.0, safe_paper_white);
    float max_channel = max(linear_bt709.r, max(linear_bt709.g, linear_bt709.b));
    if (max_channel <= 0.0) {
        return vec3(0.0);
    }
    float target_nits = max_channel * safe_paper_white;
    const float highlight_knee = 0.5;
    if (max_channel > highlight_knee) {
        float highlight_progress = (max_channel - highlight_knee) / (1.0 - highlight_knee);
        target_nits += (safe_peak - safe_paper_white) * highlight_progress * highlight_progress;
    }
    return linear_bt709 * (target_nits / max_channel);
}

vec3 bt709ToBt2020(vec3 rgb) {
    return vec3(
        dot(vec3(0.6274039, 0.3292830, 0.0433131), rgb),
        dot(vec3(0.0690973, 0.9195404, 0.0113623), rgb),
        dot(vec3(0.0163914, 0.0880133, 0.8955953), rgb)
    );
}

vec3 nitsToPq(vec3 nits) {
    vec3 normalized = clamp(nits / 10000.0, vec3(0.0), vec3(1.0));
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    vec3 safe_l = max(normalized, vec3(1e-12));
    vec3 lm1 = pow(safe_l, vec3(m1));
    vec3 pq = pow((c1 + c2 * lm1) / (1.0 + c3 * lm1), vec3(m2));
    return mix(vec3(0.0), clamp(pq, vec3(0.0), vec3(1.0)), greaterThan(normalized, vec3(0.0)));
}

void main() {
    if (any(lessThan(uv, pp.picture.xy)) || any(greaterThan(uv, pp.picture.zw))) {
        color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec4 color_linear;
#ifdef FUSED_RCAS
    if (pp.rcas_attenuation >= 0.0) {
        AU4 con;
        FsrRcasCon(con, pp.rcas_attenuation);
        AH3 c;
        FsrRcasH(c.r, c.g, c.b, AU2(gl_FragCoord.xy), con);
        // Same half-precision RCAS as the compute pass, immediately consumed
        // by gamma/output encoding instead of storing and sampling RGBA16F.
        color_linear = vec4(vec3(c), 1.0);
    } else
#endif
        color_linear = texture(texSampler, uv);
    if (pp.hdr == HDR_MODE_NATIVE) {
        color = color_linear;
    } else if (pp.hdr == HDR_MODE_AUTO) {
        vec3 rgb = sanitizeUnit(color_linear.rgb);
        if (pp.srgb_input) rgb = degamma(rgb);
        rgb = applyGameGamma(rgb, pp.gamma);
        vec3 nits_bt709 = expandSdrLinearToNits(rgb, pp.paper_white_nits, pp.peak_nits);
        vec3 nits_bt2020 = bt709ToBt2020(nits_bt709);
        color = vec4(nitsToPq(nits_bt2020), 1.0);
    } else {
        if (pp.srgb_input) color_linear.rgb = degamma(color_linear.rgb);
        color = vec4(gamma(color_linear.rgb), color_linear.a);
    }
}
