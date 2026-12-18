// Looks at what a pass rendered while it is still on the GPU: statistics of
// every watch, and the 8-bit pictures the preview window shows. This replaces
// copying every watch to the CPU each frame; Renderer::copyFrame() still does
// that for captures written to disk.
//
// The work is recorded into the caller's command buffer, so that it can share
// a submit with the drawing it looks at.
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

    // Statistics of every watch, for several passes at once. recordStats()
    // records the work over the frames the renderers drew last, which may be
    // drawn earlier in the same command buffer; once the commands have run,
    // readStats() returns the result for renderers[index]. `watches` gets one
    // entry per watch with its kind and component count filled in and no
    // pixel data.
    //
    // The numbers match computeStats except for the mean, which is summed in
    // single precision per image row and can differ in its last digits.
    //
    // The commands of the previous recordStats() must have run by the next.
    void recordStats(VkCommandBuffer cmd, const std::vector<const Renderer*>& renderers);
    std::vector<WatchStats> readStats(size_t index, std::vector<WatchResult>& watches) const;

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
        // With layer -1, a picture of the renderer's size and colour format
        // to show in place of its colour target.
        const Image* source = nullptr;
    };
    // Records the making of at most kMaxPreviews pictures. The sources may be
    // drawn, and the pictures shown, in the same command buffer. The commands
    // of the previous preview() must have run by the next.
    static constexpr size_t kMaxPreviews = 64;
    void preview(VkCommandBuffer cmd, const std::vector<Preview>& jobs);

    // Usage flags a picture image needs.
    static VkImageUsageFlags pictureUsage() {
        return VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

private:
    // Where one renderer's rows are in rows_.
    struct StatsSlot {
        const Renderer* renderer = nullptr;
        VkDeviceSize offset = 0; // in bytes
    };

    VkDescriptorSet makeSet(std::vector<VkDescriptorSet>& owner);
    void freeSets(std::vector<VkDescriptorSet>& sets);
    void bindWatchImages(VkDescriptorSet set, const Renderer& renderer);

    Gpu& gpu_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipeline statsPipeline_ = VK_NULL_HANDLE;
    VkPipeline watchPipeline_ = VK_NULL_HANDLE;
    VkPipeline colorPipeline_ = VK_NULL_HANDLE;
    Buffer rows_; // what statsMain writes: one entry per image row and layer
    std::vector<StatsSlot> slots_;
    // Sets live as long as the commands that use them: until the next batch.
    std::vector<VkDescriptorSet> statsSets_, previewSets_;
};

} // namespace gpuspy
