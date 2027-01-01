// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include "video_core/renderer_vulkan/auto_hdr.h"

namespace Vulkan::AutoHdr {

namespace {

constexpr float Epsilon = 1e-4f;

bool Near(float actual, float expected, float tolerance = Epsilon) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tolerance;
}

float ReferencePqToNits(float encoded) {
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;
    const float vp = std::pow(std::clamp(encoded, 0.0f, 1.0f), 1.0f / m2);
    return 10000.0f * std::pow(std::max(vp - c1, 0.0f) / std::max(c2 - c3 * vp, 1e-6f), 1.0f / m1);
}

class AutoHdrScenario {
public:
    void GivenEnvironment(const char* hdr, const char* paper_white, const char* peak) {
        hdr_env = hdr;
        paper_white_env = paper_white;
        peak_env = peak;
    }

    void GivenDisplayCapabilities(bool hdr_allowed_, bool surface_hdr10_, bool guest_native_hdr_) {
        hdr_allowed = hdr_allowed_;
        surface_hdr10 = surface_hdr10_;
        guest_native_hdr = guest_native_hdr_;
    }

    void GivenLuminanceTargets(float paper_white, float peak) {
        paper_white_nits = paper_white;
        peak_nits = peak;
    }

    void GivenGameGamma(float gamma_) {
        game_gamma = gamma_;
    }

    void GivenSrgbColor(Rgb color) {
        input_color = color;
    }

    void GivenLinearColor(Rgb color) {
        input_color = color;
    }

    void WhenParsingConfig() {
        parsed_config = ParseConfig(hdr_env, paper_white_env, peak_env);
    }

    void WhenResolvingMode() {
        resolved_mode = ResolveMode(hdr_allowed, surface_hdr10, guest_native_hdr);
    }

    void WhenDecodingSrgb() {
        output_color = SrgbToLinear(input_color);
    }

    void WhenConvertingGamutToBt2020() {
        output_color = Bt709ToBt2020(input_color);
    }

    void WhenExpandingLinearToNits() {
        output_color = ExpandSdrLinearToNits(input_color, paper_white_nits, peak_nits);
    }

    void WhenEncodingSrgbToPq() {
        output_color = EncodeSdrToPq(input_color, paper_white_nits, peak_nits, game_gamma);
    }

    void WhenEncodingLinearToPq() {
        output_color = EncodeSdrLinearToPq(input_color, paper_white_nits, peak_nits, game_gamma);
    }

    void ThenConfigMatches(bool enabled, float paper_white, float peak) const {
        assert(parsed_config.enabled == enabled);
        assert(Near(parsed_config.paper_white_nits, paper_white, 1e-3f));
        assert(Near(parsed_config.peak_nits, peak, 1e-3f));
    }

    void ThenResolvedModeIs(Mode expected) const {
        assert(resolved_mode == expected);
        assert(RequiresHdrSwapchain(resolved_mode) == (expected != Mode::Sdr));
    }

    void ThenOutputColorIsNear(Rgb expected, float tolerance = Epsilon) const {
        assert(Near(output_color.r, expected.r, tolerance));
        assert(Near(output_color.g, expected.g, tolerance));
        assert(Near(output_color.b, expected.b, tolerance));
    }

    void ThenOutputColorIsFiniteAndWithin(float lo, float hi) const {
        for (float c : {output_color.r, output_color.g, output_color.b}) {
            assert(std::isfinite(c));
            assert(c >= lo && c <= hi);
        }
    }

    Rgb OutputColor() const {
        return output_color;
    }

private:
    const char* hdr_env = nullptr;
    const char* paper_white_env = nullptr;
    const char* peak_env = nullptr;
    bool hdr_allowed = false;
    bool surface_hdr10 = false;
    bool guest_native_hdr = false;
    float paper_white_nits = DefaultPaperWhiteNits;
    float peak_nits = DefaultPeakNits;
    float game_gamma = 1.0f;
    Rgb input_color{};
    Rgb output_color{};
    Config parsed_config{};
    Mode resolved_mode = Mode::Sdr;
};

void DecodesSrgbToLinearAccurately(AutoHdrScenario& scenario) {
    scenario.GivenSrgbColor({0.0f, 0.04045f, 0.5f});
    scenario.WhenDecodingSrgb();
    scenario.ThenOutputColorIsNear({0.0f, 0.04045f / 12.92f, 0.21404114f}, 1e-5f);

    scenario.GivenSrgbColor({1.0f, 0.7353569f, 0.18f});
    scenario.WhenDecodingSrgb();
    scenario.ThenOutputColorIsNear({1.0f, 0.5f, 0.02721178f}, 1e-5f);
}

void SanitizesNonFiniteAndOutOfRangeSrgbInputs(AutoHdrScenario& scenario) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    scenario.GivenSrgbColor({nan, -0.5f, inf});
    scenario.WhenDecodingSrgb();
    scenario.ThenOutputColorIsNear({0.0f, 0.0f, 1.0f}, 1e-6f);

    scenario.GivenSrgbColor({-inf, 2.5f, -0.0f});
    scenario.WhenDecodingSrgb();
    scenario.ThenOutputColorIsNear({0.0f, 1.0f, 0.0f}, 1e-6f);
}

void PreservesD65WhiteAndBlackAcrossBt709ToBt2020(AutoHdrScenario& scenario) {
    scenario.GivenLinearColor({0.0f, 0.0f, 0.0f});
    scenario.WhenConvertingGamutToBt2020();
    scenario.ThenOutputColorIsNear({0.0f, 0.0f, 0.0f}, 1e-6f);

    scenario.GivenLinearColor({1.0f, 1.0f, 1.0f});
    scenario.WhenConvertingGamutToBt2020();
    scenario.ThenOutputColorIsNear({1.0f, 1.0f, 1.0f}, 1e-5f);

    scenario.GivenLinearColor({1.0f, 0.0f, 0.0f});
    scenario.WhenConvertingGamutToBt2020();
    scenario.ThenOutputColorIsNear({0.6274039f, 0.0690973f, 0.0163914f}, 1e-5f);

    scenario.GivenLinearColor({0.0f, 1.0f, 0.0f});
    scenario.WhenConvertingGamutToBt2020();
    scenario.ThenOutputColorIsNear({0.3292830f, 0.9195404f, 0.0880133f}, 1e-5f);

    scenario.GivenLinearColor({0.0f, 0.0f, 1.0f});
    scenario.WhenConvertingGamutToBt2020();
    scenario.ThenOutputColorIsNear({0.0433131f, 0.0113623f, 0.8955953f}, 1e-5f);
}

void KeepsShadowsAndMidtonesAtPaperWhiteAndExpandsHighlightsToPeak(AutoHdrScenario& scenario) {
    scenario.GivenLuminanceTargets(200.0f, 1000.0f);

    scenario.GivenLinearColor({0.0f, 0.0f, 0.0f});
    scenario.WhenExpandingLinearToNits();
    scenario.ThenOutputColorIsNear({0.0f, 0.0f, 0.0f}, 1e-6f);

    scenario.GivenLinearColor({0.25f, 0.25f, 0.25f});
    scenario.WhenExpandingLinearToNits();
    scenario.ThenOutputColorIsNear({50.0f, 50.0f, 50.0f}, 1e-3f);

    scenario.GivenLinearColor({0.5f, 0.5f, 0.5f});
    scenario.WhenExpandingLinearToNits();
    scenario.ThenOutputColorIsNear({100.0f, 100.0f, 100.0f}, 1e-3f);

    scenario.GivenLinearColor({1.0f, 1.0f, 1.0f});
    scenario.WhenExpandingLinearToNits();
    scenario.ThenOutputColorIsNear({1000.0f, 1000.0f, 1000.0f}, 1e-2f);
}

void ExpandsHighlightsSmoothlyAndMonotonically(AutoHdrScenario&) {
    constexpr float paper_white = 200.0f;
    constexpr float peak = 1000.0f;
    float prev = -1.0f;
    for (int i = 0; i <= 1000; ++i) {
        const float x = static_cast<float>(i) / 1000.0f;
        const Rgb out = ExpandSdrLinearToNits({x, x, x}, paper_white, peak);
        assert(std::isfinite(out.r));
        assert(out.r > prev);
        assert(out.r <= peak + 1e-3f);
        prev = out.r;
    }

    // C1 slope continuity at the highlight knee: left and right derivatives both equal paper_white.
    constexpr float h = 1e-3f;
    const float at_knee = ExpandSdrLinearToNits({HighlightKnee, HighlightKnee, HighlightKnee},
                                                paper_white, peak)
                              .r;
    const float below = ExpandSdrLinearToNits({HighlightKnee - h, HighlightKnee - h, HighlightKnee - h},
                                              paper_white, peak)
                            .r;
    const float above = ExpandSdrLinearToNits({HighlightKnee + h, HighlightKnee + h, HighlightKnee + h},
                                              paper_white, peak)
                            .r;
    const float left_slope = (at_knee - below) / h;
    const float right_slope = (above - at_knee) / h;
    assert(Near(left_slope, paper_white, 1.0f));
    assert(Near(right_slope, paper_white, 5.0f));
}

void PreservesHueDuringHighlightExpansion(AutoHdrScenario& scenario) {
    scenario.GivenLuminanceTargets(200.0f, 1000.0f);
    scenario.GivenLinearColor({1.0f, 0.4f, 0.1f});
    scenario.WhenExpandingLinearToNits();

    const Rgb expanded = scenario.OutputColor();
    assert(Near(expanded.r, 1000.0f, 1e-2f));
    assert(Near(expanded.g / expanded.r, 0.4f, 1e-5f));
    assert(Near(expanded.b / expanded.r, 0.1f, 1e-5f));
}

void FallsBackToLinearScalingWhenPeakEqualsPaperWhite(AutoHdrScenario& scenario) {
    scenario.GivenLuminanceTargets(250.0f, 250.0f);
    scenario.GivenLinearColor({0.8f, 0.4f, 0.2f});
    scenario.WhenExpandingLinearToNits();
    scenario.ThenOutputColorIsNear({200.0f, 100.0f, 50.0f}, 1e-3f);
}

void EncodesSt2084PqReferencePointsAndRoundTrips(AutoHdrScenario&) {
    assert(Near(NitsToPq(0.0f), 0.0f, 1e-6f));
    assert(Near(NitsToPq(100.0f), 0.5080784f, 1e-4f));
    assert(Near(NitsToPq(200.0f), 0.5791332f, 1e-4f));
    assert(Near(NitsToPq(1000.0f), 0.7518271f, 1e-4f));
    assert(Near(NitsToPq(10000.0f), 1.0f, 1e-5f));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    assert(NitsToPq(-50.0f) == 0.0f);
    assert(NitsToPq(nan) == 0.0f);
    assert(NitsToPq(-inf) == 0.0f);
    assert(NitsToPq(inf) == 1.0f);
    assert(NitsToPq(20000.0f) == 1.0f);

    float prev = -1.0f;
    for (const float nits : {0.0f, 0.1f, 1.0f, 10.0f, 50.0f, 100.0f, 200.0f, 400.0f, 1000.0f,
                             4000.0f, 10000.0f}) {
        const float pq = NitsToPq(nits);
        assert(pq > prev);
        prev = pq;
        if (nits > 0.0f) {
            const float recovered = ReferencePqToNits(pq);
            assert(Near(recovered, nits, std::max(0.05f, nits * 1e-3f)));
        }
    }
}

void EncodesFullSdrPipelineAndHonorsGameGamma(AutoHdrScenario& scenario) {
    scenario.GivenLuminanceTargets(200.0f, 1000.0f);
    scenario.GivenGameGamma(1.0f);

    scenario.GivenSrgbColor({0.0f, 0.0f, 0.0f});
    scenario.WhenEncodingSrgbToPq();
    scenario.ThenOutputColorIsNear({0.0f, 0.0f, 0.0f}, 1e-6f);

    scenario.GivenSrgbColor({1.0f, 1.0f, 1.0f});
    scenario.WhenEncodingSrgbToPq();
    const float pq_1000 = NitsToPq(1000.0f);
    scenario.ThenOutputColorIsNear({pq_1000, pq_1000, pq_1000}, 1e-4f);

    scenario.GivenLinearColor({0.25f, 0.25f, 0.25f});
    scenario.GivenGameGamma(1.0f);
    scenario.WhenEncodingLinearToPq();
    const Rgb unit_gamma_pq = scenario.OutputColor();

    scenario.GivenGameGamma(1.4f);
    scenario.WhenEncodingLinearToPq();
    const Rgb higher_gamma_pq = scenario.OutputColor();
    assert(higher_gamma_pq.r < unit_gamma_pq.r);

    scenario.GivenGameGamma(0.7f);
    scenario.WhenEncodingLinearToPq();
    const Rgb lower_gamma_pq = scenario.OutputColor();
    assert(lower_gamma_pq.r > unit_gamma_pq.r);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    scenario.GivenLinearColor({nan, -1.0f, inf});
    scenario.GivenGameGamma(nan);
    scenario.WhenEncodingLinearToPq();
    scenario.ThenOutputColorIsFiniteAndWithin(0.0f, 1.0f);
}

void ParsesEnvironmentVariablesWithSafeClampingAndDefaults(AutoHdrScenario& scenario) {
    scenario.GivenEnvironment(nullptr, nullptr, nullptr);
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(false, DefaultPaperWhiteNits, DefaultPeakNits);

    scenario.GivenEnvironment("1", "250", "1600");
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(true, 250.0f, 1600.0f);

    scenario.GivenEnvironment("true", "30", "25000");
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(true, MinPaperWhiteNits, MaxPeakNits);

    scenario.GivenEnvironment("YES", "400", "200");
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(true, 400.0f, 400.0f);

    scenario.GivenEnvironment("on", "not-a-number", "-100");
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(true, DefaultPaperWhiteNits, DefaultPeakNits);

    scenario.GivenEnvironment("0", "250", "800");
    scenario.WhenParsingConfig();
    scenario.ThenConfigMatches(false, 250.0f, 800.0f);
}

void ResolvesOutputModeFromUserSettingSurfaceAndGuest(AutoHdrScenario& scenario) {
    scenario.GivenDisplayCapabilities(false, true, false);
    scenario.WhenResolvingMode();
    scenario.ThenResolvedModeIs(Mode::Sdr);

    scenario.GivenDisplayCapabilities(false, true, true);
    scenario.WhenResolvingMode();
    scenario.ThenResolvedModeIs(Mode::Sdr);

    scenario.GivenDisplayCapabilities(true, false, false);
    scenario.WhenResolvingMode();
    scenario.ThenResolvedModeIs(Mode::Sdr);

    scenario.GivenDisplayCapabilities(true, true, false);
    scenario.WhenResolvingMode();
    scenario.ThenResolvedModeIs(Mode::AutoHdr);

    scenario.GivenDisplayCapabilities(true, true, true);
    scenario.WhenResolvingMode();
    scenario.ThenResolvedModeIs(Mode::NativeHdr);
}

} // namespace

} // namespace Vulkan::AutoHdr

int main() {
    using namespace Vulkan::AutoHdr;
    const auto run = [](const char* name, void (*test)(AutoHdrScenario&)) {
        AutoHdrScenario scenario;
        test(scenario);
        std::printf("PASS: %s\n", name);
    };
    run("decodes sRGB to linear accurately", DecodesSrgbToLinearAccurately);
    run("sanitizes non-finite and out-of-range sRGB inputs", SanitizesNonFiniteAndOutOfRangeSrgbInputs);
    run("preserves D65 white and black across BT.709 to BT.2020",
        PreservesD65WhiteAndBlackAcrossBt709ToBt2020);
    run("keeps shadows and midtones at paper white and expands highlights to peak",
        KeepsShadowsAndMidtonesAtPaperWhiteAndExpandsHighlightsToPeak);
    run("expands highlights smoothly and monotonically", ExpandsHighlightsSmoothlyAndMonotonically);
    run("preserves hue during highlight expansion", PreservesHueDuringHighlightExpansion);
    run("falls back to linear scaling when peak equals paper white",
        FallsBackToLinearScalingWhenPeakEqualsPaperWhite);
    run("encodes ST 2084 PQ reference points and round-trips",
        EncodesSt2084PqReferencePointsAndRoundTrips);
    run("encodes full SDR pipeline and honors game gamma",
        EncodesFullSdrPipelineAndHonorsGameGamma);
    run("parses environment variables with safe clamping and defaults",
        ParsesEnvironmentVariablesWithSafeClampingAndDefaults);
    run("resolves output mode from user setting, surface, and guest",
        ResolvesOutputModeFromUserSettingSurfaceAndGuest);
}
