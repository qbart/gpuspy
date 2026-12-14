// Looks at what a pass rendered while it is still on the GPU: statistics of
// every watch, and the 8-bit pictures the preview window shows. This replaces
// copying every watch to the CPU each frame; Renderer::read() still does that
// for captures written to disk.
//
// The shaders are in shaders/gpuspy_inspect.slang. Their CPU counterparts are
// computeStats, previewPixels and colorPixels.
#pragma once
#include "capture.h"
#include "gpu.h"
#include "renderer.h"
#include "shader.h"

#include <vector>

namespace gpuspy {

class Inspector {
public:
    // Compiles the shaders. Throws CompileError or GpuError.
    Inspector(Gpu& gpu, Compiler& compiler);
    ~Inspector();
    Inspector(const Inspector&) = delete;
    Inspector& operator=(const Inspector&) = delete;

    // Statistics of every watch of the frame `renderer` drew last. `watches`
    // gets one entry per watch with its kind and component count filled in and
    // no pixel data.
    //
    // The numbers match computeStats except for the mean, which is summed in
    // single precision per image row and can differ in its last digits.
    std::vector<WatchStats> stats(const Renderer& renderer, std::vector<WatchResult>& watches);

    // One picture to make: of watch `layer` with values from range[0] to
    // range[1] shown as black to white, or of the colour target when layer
    // is -1. `picture` is an RGBA8 UNORM image of the target's size with
    // storage, sampled and transfer-destination usage; whatever it held is
    // replaced and it is left in the SHADER_READ_ONLY layout.
    struct Preview {
        const Renderer* renderer = nullptr;
        int layer = -1;
        float range[2] = {0, 1};
        const Image* picture = nullptr;
    };
    void preview(const std::vector<Preview>& jobs);

    // Usage flags a picture image needs.
    static VkImageUsageFlags pictureUsage() {
        return VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

private:
    VkDescriptorSet makeSet();
    void bindWatchImages(VkDescriptorSet set, const Renderer& renderer);

    Gpu& gpu_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipeline statsPipeline_ = VK_NULL_HANDLE;
    VkPipeline watchPipeline_ = VK_NULL_HANDLE;
    VkPipeline colorPipeline_ = VK_NULL_HANDLE;
    Buffer rows_; // what statsMain writes: one entry per image row and layer
};

} // namespace gpuspy
