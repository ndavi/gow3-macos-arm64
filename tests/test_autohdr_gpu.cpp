// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "sdl_window.h"
#include "video_core/renderer_vulkan/auto_hdr.h"
#include "video_core/renderer_vulkan/host_passes/pp_pass.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_presenter.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/image.h"
#include <vk_mem_alloc.h>

namespace Vulkan::AutoHdr {

namespace {

struct PixelRgba8 {
    u8 r, g, b, a;
};

struct Unpacked10Bit {
    u32 r, g, b, a;
};

Unpacked10Bit UnpackA2B10G10R10(u32 packed) {
    return {
        .r = packed & 0x3FFu,
        .g = (packed >> 10) & 0x3FFu,
        .b = (packed >> 20) & 0x3FFu,
        .a = (packed >> 30) & 0x3u,
    };
}

u32 Quantize10Bit(float normalized) {
    return static_cast<u32>(std::lround(std::clamp(normalized, 0.0f, 1.0f) * 1023.0f));
}

class AutoHdrGpuScenario {
    static constexpr u32 Width = 64;
    static constexpr u32 Height = 32;
    static constexpr std::array<PixelRgba8, 8> Swatches = {{
        {0, 0, 0, 0},         // pure black with zero alpha
        {32, 32, 32, 0},      // deep shadow
        {128, 128, 128, 255}, // mid-gray
        {188, 188, 188, 255}, // near highlight knee
        {255, 255, 255, 255}, // peak white
        {255, 96, 16, 0},     // bright fire orange
        {24, 100, 255, 255},  // bright magic blue
        {48, 220, 64, 255},   // bright green
    }};

public:
    AutoHdrGpuScenario(Instance& instance_, Scheduler& scheduler_,
                       const vk::detail::DispatchLoaderDynamic& dispatch_)
        : instance{instance_}, scheduler{scheduler_}, d{dispatch_} {
        pp_hdr.Create(instance.GetDevice(), vk::Format::eA2B10G10R10UnormPack32);
    }

    void GivenSrgbSwatches(vk::Format view_format, bool srgb_input) {
        input_view_format = view_format;
        settings = {};
        settings.hdr = static_cast<u32>(Mode::AutoHdr);
        settings.srgb_input = srgb_input ? 1u : 0u;
        settings.paper_white_nits = 200.0f;
        settings.peak_nits = 1000.0f;
        settings.gamma = 1.0f;
        settings.rcas_attenuation = -1.0f;
        settings.picture = MovieBars::Whole;
    }

    void GivenFusedRcas(float attenuation) {
        settings.rcas_attenuation = attenuation;
    }

    void GivenMovieBars(MovieBars::Rect picture) {
        settings.picture = picture;
    }

    void GivenNativeHdrPassthrough() {
        input_view_format = vk::Format::eR8G8B8A8Unorm;
        settings = {};
        settings.hdr = static_cast<u32>(Mode::NativeHdr);
        settings.srgb_input = 0u;
        settings.rcas_attenuation = -1.0f;
        settings.picture = MovieBars::Whole;
    }

    void WhenRenderingThroughPostProcessPass() {
        const auto device = instance.GetDevice();
        const bool bgra = input_view_format == vk::Format::eB8G8R8A8Srgb ||
                          input_view_format == vk::Format::eB8G8R8A8Unorm;
        const size_t bytes = size_t(Width) * Height * 4;
        const VkBufferCreateInfo bc{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = bytes * 2,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        };
        const VmaAllocationCreateInfo ac{
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
            .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VkBuffer staging{};
        VmaAllocation allocation{};
        VmaAllocationInfo mapped{};
        assert(vmaCreateBuffer(instance.GetAllocator(), &bc, &ac, &staging, &allocation, &mapped) ==
               VK_SUCCESS);

        auto* src = static_cast<u8*>(mapped.pMappedData);
        for (u32 y = 0; y < Height; ++y) {
            for (u32 x = 0; x < Width; ++x) {
                const auto swatch = Swatches[x / 8];
                auto* p = src + (y * Width + x) * 4;
                p[bgra ? 2 : 0] = swatch.r;
                p[1] = swatch.g;
                p[bgra ? 0 : 2] = swatch.b;
                p[3] = swatch.a;
            }
        }

        VideoCore::UniqueImage input(device, instance.GetAllocator());
        VideoCore::UniqueImage output(device, instance.GetAllocator());
        input.Create({
            .flags = vk::ImageCreateFlagBits::eMutableFormat,
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .extent = {Width, Height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
        });
        auto input_view = Check(device.createImageViewUnique(
            {
                .image = input,
                .viewType = vk::ImageViewType::e2D,
                .format = input_view_format,
                .components = {vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eIdentity,
                               vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eOne},
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
            nullptr, d));

        output.Create({
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eA2B10G10R10UnormPack32,
            .extent = {Width, Height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
        });
        auto output_view = Check(device.createImageViewUnique(
            {
                .image = output,
                .viewType = vk::ImageViewType::e2D,
                .format = vk::Format::eA2B10G10R10UnormPack32,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
            nullptr, d));

        const vk::ImageSubresourceRange range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
        auto cmd = scheduler.CommandBuffer();
        vk::ImageMemoryBarrier2 to_dst{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
            .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .image = input,
            .subresourceRange = range,
        };
        cmd.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_dst}, d);
        cmd.copyBufferToImage(staging, input, vk::ImageLayout::eTransferDstOptimal,
                              vk::BufferImageCopy{
                                  .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                  .imageExtent = {Width, Height, 1},
                              },
                              d);

        const std::array prepare_barriers{
            vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .image = input,
                .subresourceRange = range,
            },
            vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .image = output,
                .subresourceRange = range,
            },
        };
        cmd.pipelineBarrier2({.imageMemoryBarrierCount = u32(prepare_barriers.size()),
                              .pImageMemoryBarriers = prepare_barriers.data()},
                             d);

        Frame frame{};
        frame.width = Width;
        frame.height = Height;
        frame.image = output;
        frame.image_view = *output_view;
        frame.is_hdr = true;
        frame.format = vk::Format::eA2B10G10R10UnormPack32;

        pp_hdr.Render(cmd, *input_view, {Width, Height}, frame, settings);

        const vk::MemoryBarrier2 to_copy{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
            .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &to_copy}, d);
        cmd.copyImageToBuffer(output, vk::ImageLayout::eGeneral, staging,
                              vk::BufferImageCopy{
                                  .bufferOffset = bytes,
                                  .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                  .imageExtent = {Width, Height, 1},
                              },
                              d);
        scheduler.Finish();

        output_pixels.resize(Width * Height);
        std::memcpy(output_pixels.data(), src + bytes, bytes);
        vmaDestroyBuffer(instance.GetAllocator(), staging, allocation);
    }

    void ThenAllSwatchesMatchCpuAutoHdrReference(u32 max_lsb_error = 1) const {
        for (u32 s = 0; s < Swatches.size(); ++s) {
            const u32 x = s * 8 + 4;
            const u32 y = Height / 2;
            const Unpacked10Bit actual = UnpackA2B10G10R10(output_pixels[y * Width + x]);
            const Rgb srgb{
                static_cast<float>(Swatches[s].r) / 255.0f,
                static_cast<float>(Swatches[s].g) / 255.0f,
                static_cast<float>(Swatches[s].b) / 255.0f,
            };
            const Rgb expected = EncodeSdrToPq(srgb, settings.paper_white_nits, settings.peak_nits,
                                               settings.gamma);
            const u32 er = Quantize10Bit(expected.r);
            const u32 eg = Quantize10Bit(expected.g);
            const u32 eb = Quantize10Bit(expected.b);
            assert(static_cast<u32>(std::abs(int(actual.r) - int(er))) <= max_lsb_error);
            assert(static_cast<u32>(std::abs(int(actual.g) - int(eg))) <= max_lsb_error);
            assert(static_cast<u32>(std::abs(int(actual.b) - int(eb))) <= max_lsb_error);
            assert(actual.a == 3u);
        }
    }

    void ThenPillarboxBarsAreZeroNitBlack() const {
        for (const u32 x : {0u, 2u, Width - 3u, Width - 1u}) {
            const Unpacked10Bit actual = UnpackA2B10G10R10(output_pixels[(Height / 2) * Width + x]);
            assert(actual.r == 0u && actual.g == 0u && actual.b == 0u && actual.a == 3u);
        }
    }

    void ThenSwatchesPassThroughUnchanged() const {
        for (u32 s = 0; s < Swatches.size(); ++s) {
            const u32 x = s * 8 + 4;
            const u32 y = Height / 2;
            const Unpacked10Bit actual = UnpackA2B10G10R10(output_pixels[y * Width + x]);
            const u32 er = Quantize10Bit(static_cast<float>(Swatches[s].r) / 255.0f);
            const u32 eg = Quantize10Bit(static_cast<float>(Swatches[s].g) / 255.0f);
            const u32 eb = Quantize10Bit(static_cast<float>(Swatches[s].b) / 255.0f);
            assert(static_cast<u32>(std::abs(int(actual.r) - int(er))) <= 1u);
            assert(static_cast<u32>(std::abs(int(actual.g) - int(eg))) <= 1u);
            assert(static_cast<u32>(std::abs(int(actual.b) - int(eb))) <= 1u);
            assert(actual.a == 3u);
        }
    }

private:
    Instance& instance;
    Scheduler& scheduler;
    const vk::detail::DispatchLoaderDynamic& d;
    HostPasses::PostProcessingPass pp_hdr;
    HostPasses::PostProcessingPass::Settings settings{};
    vk::Format input_view_format = vk::Format::eR8G8B8A8Srgb;
    std::vector<u32> output_pixels;
};

void EncodesHardwareSrgbRgbaAndBgraOnGpu(AutoHdrGpuScenario& scenario) {
    scenario.GivenSrgbSwatches(vk::Format::eR8G8B8A8Srgb, false);
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenAllSwatchesMatchCpuAutoHdrReference(1);

    scenario.GivenSrgbSwatches(vk::Format::eB8G8R8A8Srgb, false);
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenAllSwatchesMatchCpuAutoHdrReference(1);
}

void EncodesUnormSrgbInputPathOnGpu(AutoHdrGpuScenario& scenario) {
    scenario.GivenSrgbSwatches(vk::Format::eR8G8B8A8Unorm, true);
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenAllSwatchesMatchCpuAutoHdrReference(1);
}

void PreservesAutoHdrWithFusedRcasAndMovieBars(AutoHdrGpuScenario& scenario) {
    scenario.GivenSrgbSwatches(vk::Format::eR8G8B8A8Srgb, false);
    scenario.GivenFusedRcas(0.5f);
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenAllSwatchesMatchCpuAutoHdrReference(2);

    scenario.GivenSrgbSwatches(vk::Format::eR8G8B8A8Srgb, false);
    scenario.GivenMovieBars(MovieBars::Picture(3440, 1440));
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenPillarboxBarsAreZeroNitBlack();
}

void PassesThroughNativeHdrUnchanged(AutoHdrGpuScenario& scenario) {
    scenario.GivenNativeHdrPassthrough();
    scenario.WhenRenderingThroughPostProcessPass();
    scenario.ThenSwatchesPassThroughUnchanged();
}

void EnablesSwapchainColorspaceExtensionWhenSupported(
    const vk::detail::DispatchLoaderDynamic& d) {
    const auto [res, props] = vk::enumerateInstanceExtensionProperties(nullptr, d);
    assert(res == vk::Result::eSuccess);
    const bool driver_supports = std::ranges::any_of(props, [](const auto& prop) {
        return std::strcmp(prop.extensionName, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
    });
    const auto enabled = GetInstanceExtensions(Frontend::WindowSystemType::Headless, false);
    const bool requested = std::ranges::any_of(enabled, [](const char* name) {
        return std::strcmp(name, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
    });
    assert(requested == driver_supports);
}

} // namespace

} // namespace Vulkan::AutoHdr

int main() {
    using namespace Vulkan;
    using namespace Vulkan::AutoHdr;
    Instance instance(0, std::getenv("GOW3_VK_VALIDATION") != nullptr);
    vk::detail::DynamicLoader loader;
    vk::detail::DispatchLoaderDynamic d;
    d.init(loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));
    d.init(instance.GetInstance());
    d.init(instance.GetDevice());
    Scheduler scheduler(instance);

    EnablesSwapchainColorspaceExtensionWhenSupported(d);
    std::puts("PASS: enables VK_EXT_swapchain_colorspace when supported by the Vulkan instance");

    const auto run = [&](const char* name, void (*test)(AutoHdrGpuScenario&)) {
        AutoHdrGpuScenario scenario(instance, scheduler, d);
        test(scenario);
        std::printf("PASS: %s\n", name);
    };
    run("encodes hardware sRGB RGBA and BGRA inputs to 10-bit PQ on GPU",
        EncodesHardwareSrgbRgbaAndBgraOnGpu);
    run("encodes UNORM sRGB-input path to 10-bit PQ on GPU", EncodesUnormSrgbInputPathOnGpu);
    run("preserves AutoHDR with fused RCAS and movie bars on GPU",
        PreservesAutoHdrWithFusedRcasAndMovieBars);
    run("passes through native HDR unchanged on GPU", PassesThroughNativeHdrUnchanged);
}
