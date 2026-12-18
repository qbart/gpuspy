#include "inspect.h"

#include "platform.h"

#include <algorithm>
#include <cstring>

namespace gpuspy {

namespace {

// Mirrors of the structs in gpuspy_inspect.slang.
struct RowStats {
    uint32_t covered, nanCount, infCount, fired;
    uint32_t meta, unused[3];
    uint32_t finite[4];
    float lo[4], hi[4], sum[4];
};
static_assert(sizeof(RowStats) == 96, "must match RowStats in gpuspy_inspect.slang");

struct InspectParams {
    uint32_t width, height, layers, layer;
    float lo, span;
};

// Binding numbers in gpuspy_inspect.slang.
enum : uint32_t { kValues = 0, kMeta = 1, kRows = 2, kPicture = 3, kFloatColor = 4, kBindingCount = 5 };

// Sets for one batch of pictures and one of statistics, a set per pass.
const uint32_t kMaxStatsSets = 192;
const uint32_t kMaxSetsInFlight = kMaxStatsSets + (uint32_t)Inspector::kMaxPreviews;

} // namespace

Inspector::Inspector(Gpu& gpu, Compiler& compiler) : gpu_(gpu) {
    const std::string path = shaderDirectory() + "/gpuspy_inspect.slang";
    std::vector<std::vector<uint32_t>> code =
        compiler.compileCompute(path, {"statsMain", "previewWatchMain", "previewColorMain"});

    const VkDescriptorType types[kBindingCount] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
    VkDescriptorSetLayoutBinding bindings[kBindingCount] = {};
    for (uint32_t i = 0; i < kBindingCount; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = kBindingCount;
    setInfo.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(gpu_.device, &setInfo, nullptr, &setLayout_),
          "creating the inspector's descriptor set layout");

    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(InspectParams)};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout_;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;
    check(vkCreatePipelineLayout(gpu_.device, &layoutInfo, nullptr, &layout_),
          "creating the inspector's pipeline layout");

    // Sets are made for one batch of work and freed when the next one starts.
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * kMaxSetsInFlight},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSetsInFlight},
                                          {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSetsInFlight}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = kMaxSetsInFlight;
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(gpu_.device, &poolInfo, nullptr, &pool_), "creating the inspector's descriptor pool");

    const char* names[3] = {"statsMain", "previewWatchMain", "previewColorMain"};
    VkPipeline* pipelines[3] = {&statsPipeline_, &watchPipeline_, &colorPipeline_};
    for (int i = 0; i < 3; i++) {
        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code[i].size() * 4;
        moduleInfo.pCode = code[i].data();
        VkShaderModule module;
        check(vkCreateShaderModule(gpu_.device, &moduleInfo, nullptr, &module), "creating a shader module");
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main"; // Slang names every SPIR-V entry point main
        info.layout = layout_;
        VkResult result = vkCreateComputePipelines(gpu_.device, VK_NULL_HANDLE, 1, &info, nullptr, pipelines[i]);
        vkDestroyShaderModule(gpu_.device, module, nullptr);
        check(result, names[i]);
    }
}

Inspector::~Inspector() {
    vkDeviceWaitIdle(gpu_.device);
    gpu_.destroy(rows_);
    for (VkPipeline pipeline : {statsPipeline_, watchPipeline_, colorPipeline_})
        if (pipeline) vkDestroyPipeline(gpu_.device, pipeline, nullptr);
    if (pool_) vkDestroyDescriptorPool(gpu_.device, pool_, nullptr);
    if (layout_) vkDestroyPipelineLayout(gpu_.device, layout_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(gpu_.device, setLayout_, nullptr);
}

VkDescriptorSet Inspector::makeSet(std::vector<VkDescriptorSet>& owner) {
    VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = pool_;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &setLayout_;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(gpu_.device, &info, &set), "allocating a descriptor set");
    owner.push_back(set);
    return set;
}

void Inspector::freeSets(std::vector<VkDescriptorSet>& sets) {
    if (sets.empty()) return;
    check(vkFreeDescriptorSets(gpu_.device, pool_, (uint32_t)sets.size(), sets.data()), "freeing descriptor sets");
    sets.clear();
}

void Inspector::bindWatchImages(VkDescriptorSet set, const Renderer& renderer) {
    VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, renderer.watchValues().view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, renderer.watchMeta().view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet writes[2] = {};
    for (uint32_t i = 0; i < 2; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i == 0 ? kValues : kMeta;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &images[i];
    }
    vkUpdateDescriptorSets(gpu_.device, 2, writes, 0, nullptr);
}

void Inspector::recordStats(VkCommandBuffer cmd, const std::vector<const Renderer*>& renderers) {
    freeSets(statsSets_);
    slots_.assign(renderers.size(), {});

    // Every pass gets its own stretch of the rows buffer.
    const VkDeviceSize alignment = std::max<VkDeviceSize>(gpu_.properties.limits.minStorageBufferOffsetAlignment, 4);
    VkDeviceSize size = 0;
    uint32_t watching = 0;
    for (size_t i = 0; i < renderers.size(); i++) {
        const Renderer& renderer = *renderers[i];
        slots_[i].renderer = &renderer;
        const VkDeviceSize layers = renderer.program().watches.size();
        if (!layers) continue;
        size = (size + alignment - 1) / alignment * alignment;
        slots_[i].offset = size;
        size += renderer.settings().height * layers * sizeof(RowStats);
        watching++;
    }
    if (!watching) return;
    if (watching > kMaxStatsSets)
        throw GpuError("more than " + std::to_string(kMaxStatsSets) + " passes with watches");
    if (rows_.size < size) {
        gpu_.destroy(rows_);
        rows_ = gpu_.createBuffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, statsPipeline_);
    for (const StatsSlot& slot : slots_) {
        const Renderer& renderer = *slot.renderer;
        const uint32_t layers = (uint32_t)renderer.program().watches.size();
        if (!layers) continue;
        const uint32_t width = renderer.settings().width, height = renderer.settings().height;

        VkDescriptorSet set = makeSet(statsSets_);
        bindWatchImages(set, renderer);
        VkDescriptorBufferInfo buffer{rows_.buffer, slot.offset, (VkDeviceSize)height * layers * sizeof(RowStats)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.dstBinding = kRows;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &buffer;
        vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);

        InspectParams params{width, height, layers, 0, 0, 1};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        vkCmdDispatch(cmd, (height + 63) / 64, layers, 1); // 64 rows per group, one group row per layer
    }
}

std::vector<WatchStats> Inspector::readStats(size_t index, std::vector<WatchResult>& watches) const {
    const StatsSlot& slot = slots_.at(index);
    const std::vector<Watch>& declared = slot.renderer->program().watches;
    const uint32_t layers = (uint32_t)declared.size();
    const uint32_t height = slot.renderer->settings().height;
    watches.assign(layers, {});
    for (uint32_t i = 0; i < layers; i++) watches[i].watch = declared[i];
    std::vector<WatchStats> out(layers);
    if (!layers) return out;

    // Merge the rows the way computeStats walks the pixels.
    const RowStats* rows = (const RowStats*)((const uint8_t*)rows_.mapped + slot.offset);
    for (uint32_t layer = 0; layer < layers; layer++) {
        WatchStats& s = out[layer];
        uint64_t finite[4] = {0, 0, 0, 0};
        double sum[4] = {0, 0, 0, 0};
        uint32_t meta = 0;
        for (uint32_t y = 0; y < height; y++) {
            const RowStats& row = rows[(size_t)layer * height + y];
            if (!row.covered) continue;
            if (!meta) meta = row.meta;
            s.covered += row.covered;
            s.nanCount += row.nanCount;
            s.infCount += row.infCount;
            s.fired += row.fired;
            for (int c = 0; c < 4; c++) {
                if (!row.finite[c]) continue;
                s.min[c] = finite[c] ? std::min(s.min[c], row.lo[c]) : row.lo[c];
                s.max[c] = finite[c] ? std::max(s.max[c], row.hi[c]) : row.hi[c];
                sum[c] += row.sum[c];
                finite[c] += row.finite[c];
            }
        }
        watches[layer].kind = (WatchKind)(meta >> 8);
        watches[layer].components = meta & 0xff;
        for (int c = 0; c < 4; c++) {
            s.finite[c] = finite[c] > 0;
            // The rows are summed in single precision, so the mean of many equal
            // values can land a hair outside them; a mean is never outside.
            if (finite[c]) s.mean[c] = std::clamp(sum[c] / (double)finite[c], (double)s.min[c], (double)s.max[c]);
        }
        if (watches[layer].kind != WatchKind::Trigger) s.fired = 0;
    }
    return out;
}

void Inspector::preview(VkCommandBuffer cmd, const std::vector<Preview>& jobs) {
    freeSets(previewSets_);
    if (jobs.size() > kMaxPreviews)
        throw GpuError("more than " + std::to_string(kMaxPreviews) + " pictures at once");

    for (const Preview& job : jobs) {
        const Renderer& renderer = *job.renderer;
        const Image& picture = *job.picture;
        const Image& color = job.layer < 0 && job.source ? *job.source : renderer.colorTarget();
        const uint32_t width = renderer.settings().width, height = renderer.settings().height;
        const bool floatColor = renderer.settings().colorFormat == ColorFormat::Rgba32f;

        if (job.layer < 0 && !floatColor) {
            // 8-bit targets are shown as the bytes they store, sRGB ones
            // included: copying between the two formats keeps the bytes.
            transition(cmd, color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            transition(cmd, picture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageCopy copy{};
            copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.extent = {width, height, 1};
            vkCmdCopyImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, picture.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            transition(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            transition(cmd, picture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            continue;
        }

        VkDescriptorSet set = makeSet(previewSets_);
        VkDescriptorImageInfo target{VK_NULL_HANDLE, picture.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo source{VK_NULL_HANDLE, color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[2] = {};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set;
        writes[0].dstBinding = kPicture;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[0].pImageInfo = &target;
        uint32_t writeCount = 1;
        if (job.layer < 0) {
            writes[1] = writes[0];
            writes[1].dstBinding = kFloatColor;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            writes[1].pImageInfo = &source;
            writeCount = 2;
        } else {
            bindWatchImages(set, renderer);
        }
        vkUpdateDescriptorSets(gpu_.device, writeCount, writes, 0, nullptr);

        InspectParams params{width, height, 0, (uint32_t)std::max(job.layer, 0), job.range[0],
                             job.range[1] - job.range[0]};
        transition(cmd, picture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, job.layer < 0 ? colorPipeline_ : watchPipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        transition(cmd, picture, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
}

} // namespace gpuspy
