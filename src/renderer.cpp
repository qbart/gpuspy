#include "renderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gpuspy {
namespace {

const VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
const VkFormat kValuesFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
const VkFormat kMetaFormat = VK_FORMAT_R32_UINT;

// Layout of GpuspyParams in gpuspy.slang.
struct SpyParams {
    uint32_t enabled;
    uint32_t layerCount;
    uint32_t shape;
    uint32_t unused;
    float shapeRows[16];
};

VkShaderModule createModule(Gpu& gpu, const std::vector<uint32_t>& code) {
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size() * 4;
    info.pCode = code.data();
    VkShaderModule module;
    check(vkCreateShaderModule(gpu.device, &info, nullptr, &module), "creating a shader module");
    return module;
}

// Adds the EarlyFragmentTests execution mode to a fragment shader, so that
// fragments failing the depth test never run (and never write a watch).
// Returns false, leaving the code untouched, when the shader writes depth
// itself: the two cannot be combined.
bool addEarlyFragmentTests(std::vector<uint32_t>& code) {
    const uint32_t opEntryPoint = 15, opExecutionMode = 16;
    const uint32_t modelFragment = 4, modeEarlyFragmentTests = 9, modeDepthReplacing = 12;
    uint32_t entry = 0;
    size_t insertAt = 0;
    bool alreadyEarly = false;
    for (size_t i = 5; i < code.size();) {
        uint32_t op = code[i] & 0xffff, words = code[i] >> 16;
        if (words == 0 || i + words > code.size()) break;
        if (op == opEntryPoint) {
            if (code[i + 1] == modelFragment) entry = code[i + 2];
            insertAt = i + words; // execution modes go after the last entry point
        } else if (op == opExecutionMode && code[i + 1] == entry) {
            if (code[i + 2] == modeDepthReplacing) return false;
            if (code[i + 2] == modeEarlyFragmentTests) alreadyEarly = true;
        }
        i += words;
    }
    if (!entry || !insertAt) return false;
    if (!alreadyEarly) {
        uint32_t instruction[3] = {(3u << 16) | opExecutionMode, entry, modeEarlyFragmentTests};
        code.insert(code.begin() + (ptrdiff_t)insertAt, instruction, instruction + 3);
    }
    return true;
}

// Marks the position a stage hands to the rasterizer as invariant, so that
// the depth pre-pass and the pass after it, two pipelines with the same
// vertex shader, put every vertex in exactly the same place. Without it a
// driver may compile the shader differently for each (Metal does), the
// depths differ in the last bit, and pixels pass the equal-depth test in
// neither: the watches have holes in them.
void addInvariantPosition(std::vector<uint32_t>& code) {
    const uint32_t opDecorate = 71, opMemberDecorate = 72, builtIn = 11, position = 0, invariant = 18;
    std::vector<std::pair<size_t, std::vector<uint32_t>>> inserts;
    std::vector<uint32_t> already;
    for (size_t i = 5; i < code.size();) {
        const uint32_t op = code[i] & 0xffff, words = code[i] >> 16;
        if (words == 0 || i + words > code.size()) return;
        if (op == opDecorate && words >= 3 && code[i + 2] == invariant) already.push_back(code[i + 1]);
        if (op == opDecorate && words >= 4 && code[i + 2] == builtIn && code[i + 3] == position)
            inserts.push_back({i + words, {(3u << 16) | opDecorate, code[i + 1], invariant}});
        if (op == opMemberDecorate && words >= 5 && code[i + 3] == builtIn && code[i + 4] == position)
            inserts.push_back({i + words, {(4u << 16) | opMemberDecorate, code[i + 1], code[i + 2], invariant}});
        i += words;
    }
    for (auto it = inserts.rbegin(); it != inserts.rend(); ++it) {
        if (it->second.size() == 3 && std::find(already.begin(), already.end(), it->second[1]) != already.end())
            continue;
        code.insert(code.begin() + (ptrdiff_t)it->first, it->second.begin(), it->second.end());
    }
}

VkFormat floatFormat(uint32_t components) {
    switch (components) {
    case 1: return VK_FORMAT_R32_SFLOAT;
    case 2: return VK_FORMAT_R32G32_SFLOAT;
    case 3: return VK_FORMAT_R32G32B32_SFLOAT;
    default: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}

Image uploadTexture(Gpu& gpu, const TextureData& texture) {
    if (texture.width == 0 || texture.height == 0 ||
        texture.rgba.size() != (size_t)texture.width * texture.height * 4)
        throw GpuError("texture data does not match its size");
    Image image = gpu.createImage(texture.width, texture.height, 1,
                                  texture.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  VK_IMAGE_ASPECT_COLOR_BIT, false);
    Buffer staging = gpu.createBuffer(texture.rgba.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    memcpy(staging.mapped, texture.rgba.data(), texture.rgba.size());
    gpu.submit([&](VkCommandBuffer cmd) {
        transition(cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {texture.width, texture.height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        transition(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    gpu.destroy(staging);
    return image;
}

} // namespace

Renderer::Renderer(Gpu& gpu, const ShaderProgram& program, const MeshData& mesh,
                   const RenderSettings& settings)
    : gpu_(gpu), program_(program), settings_(settings) {
    try {
        const uint32_t width = settings_.width, height = settings_.height;
        const uint32_t layers = (uint32_t)program_.watches.size();
        const bool watching = layers > 0;
        const bool compute = program_.compute();
        const bool traced = program_.traced();
        const bool grid = compute || traced; // fills a picture cell by cell
        const bool meshed = program_.meshed();
        stages_ = compute  ? VK_SHADER_STAGE_COMPUTE_BIT
                  : traced ? VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
                                 VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR
                  : meshed ? VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT
                           : VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        const char* const gridShader = traced ? "ray generation shader" : "compute shader";
        if (traced) {
            if (!gpu_.rayTracing)
                throw GpuError("the shader has shaders that trace rays (ray generation, miss, hit), and this "
                               "device (" + gpu_.deviceName + ") cannot run those (VK_KHR_ray_tracing_pipeline)");
            if (settings_.rayDepth > gpu_.maxRayDepth)
                throw GpuError("\"rayDepth\" asks for rays " + std::to_string(settings_.rayDepth) +
                               " deep; this device goes " + std::to_string(gpu_.maxRayDepth) + " deep at most");
            // Deep enough for a hit shader to trace a ray whose hit shader
            // traces one more, where the device goes that far.
            rayDepth_ = settings_.rayDepth ? settings_.rayDepth : std::min(gpu_.maxRayDepth, 3u);
        }
        if (meshed) {
            const bool task = !program_.taskSpirv.empty();
            if (task) stages_ |= VK_SHADER_STAGE_TASK_BIT_EXT;
            if (!gpu_.meshShader || (task && !gpu_.taskShader))
                throw GpuError(std::string("the shader has a ") + (gpu_.meshShader ? "task" : "mesh") +
                               " shader, and this device (" + gpu_.deviceName + ") has none (VK_EXT_mesh_shader)");
            if (program_.meshVertices > gpu_.maxMeshVertices || program_.meshPrimitives > gpu_.maxMeshPrimitives)
                throw GpuError("the mesh shader hands on up to " + std::to_string(program_.meshVertices) +
                               " vertices and " + std::to_string(program_.meshPrimitives) +
                               " primitives at a time; this device takes at most " +
                               std::to_string(gpu_.maxMeshVertices) + " and " + std::to_string(gpu_.maxMeshPrimitives));
        }
        if (program_.tessellated()) {
            stages_ |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
            if (!gpu_.tessellation)
                throw GpuError("the shader has a hull and a domain shader, and this device (" + gpu_.deviceName +
                               ") has no tessellation");
            // A mesh is handed over as its triangles, one patch each.
            if (program_.patchPoints != 3)
                throw std::runtime_error("the hull shader takes patches of " + std::to_string(program_.patchPoints) +
                                         " control points; gpuspy hands a mesh over as triangles, so it has to "
                                         "take InputPatch<..., 3>");
        }
        if (program_.geometry()) {
            stages_ |= VK_SHADER_STAGE_GEOMETRY_BIT;
            if (!gpu_.geometry)
                throw GpuError("the shader has a geometry shader, and this device (" + gpu_.deviceName +
                               ") has none");
            // The same goes for what a geometry shader takes. After a
            // tessellator it is whatever that makes.
            if (!program_.tessellated() && program_.geometryInput != "triangle")
                throw std::runtime_error("the geometry shader takes a " + program_.geometryInput +
                                         "; gpuspy hands a mesh over as triangles, so it has to take "
                                         "`triangle ... input[3]`");
        }

        if (!grid && program_.colorOutputCount != 1)
            throw GpuError("the fragment shader must return exactly one colour (it returns " +
                           std::to_string(program_.colorOutputCount) + ")");
        if (layers > gpu_.properties.limits.maxImageArrayLayers)
            throw GpuError("the shader has " + std::to_string(layers) + " watches but this device "
                           "supports at most " + std::to_string(gpu_.properties.limits.maxImageArrayLayers));
        // A location holds four components, and the limits count components.
        const auto& limits = gpu_.properties.limits;
        const uint32_t outputs = program_.meshed()       ? limits.maxFragmentInputComponents
                                 : program_.geometry()   ? limits.maxGeometryOutputComponents
                                 : program_.tessellated() ? limits.maxTessellationEvaluationOutputComponents
                                                          : limits.maxVertexOutputComponents;
        const uint32_t locations = std::min(outputs, limits.maxFragmentInputComponents) / 4;
        if (program_.varyingLocations > locations) {
            size_t carried = 0;
            for (auto& watch : program_.watches) carried += watch.carried;
            const std::string stage = stageName(program_.carrier);
            throw GpuError("the " + stage + " shader would need " + std::to_string(program_.varyingLocations) +
                           " outputs, " + std::to_string(carried) + " of its watches included, but " +
                           "this device passes at most " + std::to_string(locations) +
                           " to the fragment shader; watch fewer values in the " + stage + " shader at a time");
        }
        // A geometry shader is also limited in what all its vertices take
        // together, the position included.
        const uint64_t emitted = (uint64_t)(program_.varyingLocations * 4 + 4) * program_.geometryVertices;
        if (program_.geometry() && emitted > limits.maxGeometryTotalOutputComponents) {
            size_t carried = 0;
            for (auto& watch : program_.watches) carried += watch.carried;
            throw GpuError("the geometry shader would emit " + std::to_string(emitted) + " numbers for its " +
                           std::to_string(program_.geometryVertices) + " vertices, " + std::to_string(carried) +
                           " watches included, but this device takes at most " +
                           std::to_string(limits.maxGeometryTotalOutputComponents) +
                           "; watch fewer values in the geometry shader at a time");
        }
        const ShaderParam* output = nullptr; // the image a compute shader writes its picture to
        for (auto& p : program_.params) {
            if (p.kind == ParamKind::Unsupported || (p.kind == ParamKind::StorageImage && !grid))
                throw GpuError("shader parameter '" + p.name + "' of type '" + p.typeName +
                               "' is not supported yet (supported: ConstantBuffer, push constants, "
                               "Texture2D, Sampler2D, SamplerState, StructuredBuffer, "
                               "RaytracingAccelerationStructure, and in a compute or ray generation shader one "
                               "RWTexture2D of floats)");
            if (p.kind == ParamKind::Rays) unplaced_.insert(p.name);
            if (p.kind != ParamKind::StorageImage) continue;
            if (output)
                throw GpuError(std::string("the ") + gridShader + " has two images to write to, '" + output->name +
                               "' and '" + p.name + "'; a pass has one output for now");
            output = &p;
        }
        if ((program_.rayQuery || (!unplaced_.empty() && !traced)) && !gpu_.rayQuery)
            throw GpuError("the shader traces rays, and this device (" + gpu_.deviceName +
                           ") has no acceleration structures or no ray queries");
        if (program_.positionFetch && !gpu_.positionFetch)
            throw GpuError("the shader asks for the corners of the triangle a ray hit, and this device (" +
                           gpu_.deviceName + ") cannot tell (VK_KHR_ray_tracing_position_fetch)");
        if (output) {
            // The image has the format the shader names. A shader that names
            // none takes what the pass asks for, sRGB excepted: that cannot
            // be written to from a compute shader, and floats are the closest.
            if (output->imageFormat == "rgba32f") settings_.colorFormat = ColorFormat::Rgba32f;
            else if (output->imageFormat == "rgba8") settings_.colorFormat = ColorFormat::Rgba8;
            else if (!output->imageFormat.empty())
                throw GpuError("'" + output->name + "' is declared with [format(\"" + output->imageFormat +
                               "\")]; gpuspy can make it rgba32f or rgba8, or leave the attribute out");
            else if (!gpu_.storageWithoutFormat)
                throw GpuError("this device needs '" + output->name + "' to name its format: write "
                               "[format(\"rgba32f\")] or [format(\"rgba8\")] in front of it");
        }
        if (grid && settings_.colorFormat == ColorFormat::Rgba8Srgb) settings_.colorFormat = ColorFormat::Rgba32f;

        colorFormat_ = settings_.colorFormat == ColorFormat::Rgba8       ? VK_FORMAT_R8G8B8A8_UNORM
                       : settings_.colorFormat == ColorFormat::Rgba8Srgb ? VK_FORMAT_R8G8B8A8_SRGB
                                                                         : VK_FORMAT_R32G32B32A32_SFLOAT;

        // Render targets. The buffers they are read back into are made by
        // the first read().
        const VkImageUsageFlags readable = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_SAMPLED_BIT; // later passes can read it
        if (grid) {
            color_ = gpu_.createImage(width, height, 1, colorFormat_,
                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | readable,
                                      VK_IMAGE_ASPECT_COLOR_BIT, false);
        } else {
            color_ = gpu_.createImage(width, height, 1, colorFormat_, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | readable,
                                      VK_IMAGE_ASPECT_COLOR_BIT, false);
            depth_ = gpu_.createImage(width, height, 1, kDepthFormat,
                                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                      VK_IMAGE_ASPECT_DEPTH_BIT, false);
        }
        if (watching) {
            VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            watchValues_ = gpu_.createImage(width, height, layers, kValuesFormat, usage,
                                            VK_IMAGE_ASPECT_COLOR_BIT, true);
            watchMeta_ = gpu_.createImage(width, height, layers, kMetaFormat, usage,
                                          VK_IMAGE_ASPECT_COLOR_BIT, true);
            spyEnabled_ = gpu_.createBuffer(sizeof(SpyParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            spyDisabled_ = gpu_.createBuffer(sizeof(SpyParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            SpyParams on{1, layers, 0, 0, {}}, off{0, layers, 0, 0, {}};
            memcpy(spyEnabled_.mapped, &on, sizeof on);
            memcpy(spyDisabled_.mapped, &off, sizeof off);
        }

        // Descriptor set layouts, built from the shader's reflection data.
        uint32_t setCount = watching ? program_.spySet + 1 : 0;
        for (auto& p : program_.params)
            if (p.kind != ParamKind::PushConstants) setCount = std::max(setCount, p.set + 1);
        if (setCount > gpu_.properties.limits.maxBoundDescriptorSets)
            throw GpuError("the shader needs " + std::to_string(setCount) +
                           " descriptor sets but this device supports " +
                           std::to_string(gpu_.properties.limits.maxBoundDescriptorSets));

        std::vector<std::vector<VkDescriptorSetLayoutBinding>> bindings(setCount);
        std::map<VkDescriptorType, uint32_t> descriptorCounts;
        auto addBinding = [&](uint32_t set, uint32_t binding, VkDescriptorType type) {
            bindings[set].push_back({binding, type, 1, stages_, nullptr});
            descriptorCounts[type]++;
        };
        for (auto& p : program_.params) {
            switch (p.kind) {
            case ParamKind::UniformBuffer:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                break;
            case ParamKind::Texture:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                break;
            case ParamKind::Sampler:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_SAMPLER);
                break;
            case ParamKind::CombinedTexture:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                break;
            case ParamKind::StorageImage:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                break;
            case ParamKind::Rays:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
                break;
            case ParamKind::Buffer:
                addBinding(p.set, p.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                break;
            default:
                break;
            }
        }
        if (watching) {
            addBinding(program_.spySet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            addBinding(program_.spySet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            addBinding(program_.spySet, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        }
        for (auto& setBindings : bindings) {
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = (uint32_t)setBindings.size();
            info.pBindings = setBindings.data();
            VkDescriptorSetLayout layout;
            check(vkCreateDescriptorSetLayout(gpu_.device, &info, nullptr, &layout),
                  "creating a descriptor set layout");
            setLayouts_.push_back(layout);
        }

        for (auto& p : program_.params)
            if (p.kind == ParamKind::PushConstants) {
                if (pushConstants_) throw GpuError("only one push constant block is supported");
                pushConstants_ = &p;
            }
        VkPushConstantRange pushRange{stages_, 0, 0};
        if (pushConstants_) pushRange.size = (pushConstants_->size + 3) & ~3u;
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = (uint32_t)setLayouts_.size();
        layoutInfo.pSetLayouts = setLayouts_.data();
        layoutInfo.pushConstantRangeCount = pushConstants_ ? 1 : 0;
        layoutInfo.pPushConstantRanges = &pushRange;
        check(vkCreatePipelineLayout(gpu_.device, &layoutInfo, nullptr, &pipelineLayout_),
              "creating the pipeline layout");

        // Descriptor sets. The watch set exists twice: once with watching
        // switched on and once switched off for the depth pre-pass.
        if (watching) {
            descriptorCounts[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER]++;
            descriptorCounts[VK_DESCRIPTOR_TYPE_STORAGE_IMAGE] += 2;
        }
        std::vector<VkDescriptorPoolSize> poolSizes;
        for (auto& [type, count] : descriptorCounts) poolSizes.push_back({type, count});
        if (!poolSizes.empty()) {
            VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            poolInfo.maxSets = setCount + 1;
            poolInfo.poolSizeCount = (uint32_t)poolSizes.size();
            poolInfo.pPoolSizes = poolSizes.data();
            check(vkCreateDescriptorPool(gpu_.device, &poolInfo, nullptr, &descriptorPool_),
                  "creating the descriptor pool");
        }
        auto allocateSet = [&](uint32_t set) {
            VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            info.descriptorPool = descriptorPool_;
            info.descriptorSetCount = 1;
            info.pSetLayouts = &setLayouts_[set];
            VkDescriptorSet result;
            check(vkAllocateDescriptorSets(gpu_.device, &info, &result), "allocating a descriptor set");
            return result;
        };
        sets_.assign(setCount, VK_NULL_HANDLE);
        for (uint32_t i = 0; i < setCount; i++) {
            if (bindings[i].empty()) continue;
            if (watching && i == program_.spySet) {
                spySetEnabled_ = allocateSet(i);
                spySetDisabled_ = allocateSet(i);
            } else {
                sets_[i] = allocateSet(i);
            }
        }

        VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_REPEAT;
        check(vkCreateSampler(gpu_.device, &samplerInfo, nullptr, &sampler_), "creating the sampler");
        samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(gpu_.device, &samplerInfo, nullptr, &clampSampler_), "creating the sampler");
        whiteTexture_ = uploadTexture(gpu_, {1, 1, {255, 255, 255, 255}, false});

        // Every binding gets something valid up front: zeroed uniform buffers
        // and a white texture, until the caller provides real inputs.
        for (auto& p : program_.params) {
            if (p.kind == ParamKind::UniformBuffer) {
                BufferParam bp{&p, gpu_.createBuffer(std::max<uint32_t>(p.size, 16),
                                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT), {}};
                VkDescriptorBufferInfo bufferInfo{bp.buffer.buffer, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                write.dstSet = sets_[p.set];
                write.dstBinding = p.binding;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                write.pBufferInfo = &bufferInfo;
                vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
                buffers_.push_back(std::move(bp));
            } else if (p.kind == ParamKind::PushConstants) {
                buffers_.push_back({&p, {}, std::vector<uint8_t>((p.size + 3) & ~3u, 0)});
            } else if (p.kind == ParamKind::Sampler) {
                writeSamplerDescriptor(p, Wrap::Repeat);
            } else if (p.kind == ParamKind::StorageImage) {
                VkDescriptorImageInfo imageInfo{VK_NULL_HANDLE, color_.view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                write.dstSet = sets_[p.set];
                write.dstBinding = p.binding;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                write.pImageInfo = &imageInfo;
                vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
            } else if (p.kind == ParamKind::Buffer) {
                // One element of zeros until setBuffer() gives it more.
                const std::vector<uint8_t> zeros(std::max<uint32_t>(p.stride, 16), 0);
                setBuffer(p.name, zeros.data(), zeros.size());
            } else if (p.kind == ParamKind::Rays) {
                // Nothing stands in for what rays can hit: setRays() has to
                // be called before the first draw().
            } else {
                writeTextureDescriptor(p, whiteTexture_.view, Wrap::Repeat);
            }
        }
        if (watching) {
            for (bool enabled : {true, false}) {
                VkDescriptorSet set = enabled ? spySetEnabled_ : spySetDisabled_;
                VkDescriptorBufferInfo bufferInfo{(enabled ? spyEnabled_ : spyDisabled_).buffer, 0,
                                                  VK_WHOLE_SIZE};
                VkDescriptorImageInfo valuesInfo{VK_NULL_HANDLE, watchValues_.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo metaInfo{VK_NULL_HANDLE, watchMeta_.view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet writes[3] = {};
                for (int i = 0; i < 3; i++) {
                    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet = set;
                    writes[i].dstBinding = (uint32_t)i;
                    writes[i].descriptorCount = 1;
                }
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                writes[0].pBufferInfo = &bufferInfo;
                writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[1].pImageInfo = &valuesInfo;
                writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[2].pImageInfo = &metaInfo;
                vkUpdateDescriptorSets(gpu_.device, 3, writes, 0, nullptr);
            }
        }

        if (compute) {
            computeModule_ = createModule(gpu_, program_.computeSpirv);
            createComputePipeline();
            return;
        }
        if (traced) {
            createRayPipeline();
            return;
        }

        // Vertex data: one buffer per mesh stream the shader reads.
        std::map<std::string, uint32_t> streamBinding;
        for (auto& input : program_.vertexInputs) {
            std::string streamName;
            auto mapped = settings_.vertexMap.find(input.name);
            if (mapped != settings_.vertexMap.end()) streamName = mapped->second;
            else streamName = guessStream(input.name, input.semantic, input.semanticIndex);
            const MeshStream* stream = streamName.empty() ? nullptr : mesh.find(streamName);
            if (!stream)
                throw GpuError("vertex input '" + input.name + "' (location " +
                               std::to_string(input.location) + ") " +
                               (streamName.empty() ? "could not be matched to a mesh attribute"
                                                   : "needs the mesh attribute '" + streamName + "', which the mesh does not have") +
                               "; the mesh provides: " + mesh.streamNames() +
                               ". Map it in the project file: \"vertex\": {\"" + input.name +
                               "\": \"<attribute>\"}");
            if (input.scalar != ScalarKind::Float)
                throw GpuError("vertex input '" + input.name + "' must be a float type");
            auto [it, isNew] = streamBinding.try_emplace(streamName, (uint32_t)vertexBuffers_.size());
            if (isNew) {
                Buffer buffer = gpu_.createBuffer(stream->data.size() * sizeof(float),
                                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
                memcpy(buffer.mapped, stream->data.data(), stream->data.size() * sizeof(float));
                vertexBuffers_.push_back(buffer);
                vertexBindings_.push_back({it->second, stream->components * (uint32_t)sizeof(float),
                                           VK_VERTEX_INPUT_RATE_VERTEX});
            }
            vertexAttributes_.push_back({input.location, it->second, floatFormat(stream->components), 0});
        }
        // A mesh shader draws no mesh by itself: what it needs of one it
        // reads from buffers.
        if (!meshed) {
            indexCount_ = (uint32_t)mesh.indices.size();
            indexBuffer_ = gpu_.createBuffer(std::max<size_t>(mesh.indices.size(), 1) * sizeof(uint32_t),
                                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            memcpy(indexBuffer_.mapped, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
        }

        // Pipelines. When watching, a depth pre-pass runs first and the real
        // pass then tests for equal depth with early fragment tests, so exactly
        // the visible fragment of each pixel writes its watches.
        // Whichever stage places the vertices for the rasterizer.
        for (auto* code : {&program_.vertexSpirv, &program_.domainSpirv, &program_.geometrySpirv, &program_.meshSpirv})
            if (!code->empty()) addInvariantPosition(*code);
        if (meshed) {
            meshModule_ = createModule(gpu_, program_.meshSpirv);
            if (!program_.taskSpirv.empty()) taskModule_ = createModule(gpu_, program_.taskSpirv);
        } else {
            vertexModule_ = createModule(gpu_, program_.vertexSpirv);
        }
        fragmentModule_ = createModule(gpu_, program_.fragmentSpirv);
        if (program_.tessellated()) {
            hullModule_ = createModule(gpu_, program_.hullSpirv);
            domainModule_ = createModule(gpu_, program_.domainSpirv);
        }
        if (program_.geometry()) geometryModule_ = createModule(gpu_, program_.geometrySpirv);
        std::vector<uint32_t> early = program_.fragmentSpirv;
        twoPass_ = watching && addEarlyFragmentTests(early);
        if (twoPass_) fragmentEarlyModule_ = createModule(gpu_, early);
        createPipelines(false);
        if (settings_.wireframe && !setWireframe(true))
            throw std::runtime_error("\"wireframe\" is set, and this device cannot draw triangles as their edges");
    } catch (...) {
        destroyAll();
        throw;
    }
}

Renderer::~Renderer() { destroyAll(); }

void Renderer::destroyAll() {
    VkDevice device = gpu_.device;
    vkDeviceWaitIdle(device);
    if (pipeline_) vkDestroyPipeline(device, pipeline_, nullptr);
    if (depthPipeline_) vkDestroyPipeline(device, depthPipeline_, nullptr);
    if (linePipeline_) vkDestroyPipeline(device, linePipeline_, nullptr);
    if (lineDepthPipeline_) vkDestroyPipeline(device, lineDepthPipeline_, nullptr);
    if (vertexModule_) vkDestroyShaderModule(device, vertexModule_, nullptr);
    if (fragmentModule_) vkDestroyShaderModule(device, fragmentModule_, nullptr);
    if (hullModule_) vkDestroyShaderModule(device, hullModule_, nullptr);
    if (domainModule_) vkDestroyShaderModule(device, domainModule_, nullptr);
    if (geometryModule_) vkDestroyShaderModule(device, geometryModule_, nullptr);
    if (meshModule_) vkDestroyShaderModule(device, meshModule_, nullptr);
    if (taskModule_) vkDestroyShaderModule(device, taskModule_, nullptr);
    if (fragmentEarlyModule_) vkDestroyShaderModule(device, fragmentEarlyModule_, nullptr);
    if (computeModule_) vkDestroyShaderModule(device, computeModule_, nullptr);
    for (VkShaderModule module : rayModules_) vkDestroyShaderModule(device, module, nullptr);
    rayModules_.clear();
    gpu_.destroy(rayTable_);
    if (pipelineLayout_) vkDestroyPipelineLayout(device, pipelineLayout_, nullptr);
    if (descriptorPool_) vkDestroyDescriptorPool(device, descriptorPool_, nullptr);
    if (shapePool_) vkDestroyDescriptorPool(device, shapePool_, nullptr);
    shapePool_ = VK_NULL_HANDLE;
    for (auto& target : shapeTargets_) {
        gpu_.destroy(target.color);
        gpu_.destroy(target.params);
        gpu_.destroy(target.readback);
    }
    shapeTargets_.clear();
    shapeViewCount_ = 0;
    for (auto layout : setLayouts_) vkDestroyDescriptorSetLayout(device, layout, nullptr);
    if (sampler_) vkDestroySampler(device, sampler_, nullptr);
    if (clampSampler_) vkDestroySampler(device, clampSampler_, nullptr);
    for (auto& [name, image] : textures_) gpu_.destroy(image);
    gpu_.destroy(whiteTexture_);
    for (auto& bp : buffers_) gpu_.destroy(bp.buffer);
    for (auto& [name, buffer] : lists_) gpu_.destroy(buffer);
    lists_.clear();
    for (auto& b : vertexBuffers_) gpu_.destroy(b);
    for (Buffer* b : {&indexBuffer_, &colorReadback_, &valuesReadback_, &metaReadback_, &probeReadback_,
                      &spyEnabled_, &spyDisabled_})
        gpu_.destroy(*b);
    for (Image* im : {&color_, &depth_, &watchValues_, &watchMeta_}) gpu_.destroy(*im);
    pipeline_ = depthPipeline_ = linePipeline_ = lineDepthPipeline_ = VK_NULL_HANDLE;
    vertexModule_ = fragmentModule_ = fragmentEarlyModule_ = computeModule_ = VK_NULL_HANDLE;
    hullModule_ = domainModule_ = geometryModule_ = meshModule_ = taskModule_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    descriptorPool_ = VK_NULL_HANDLE;
    sampler_ = clampSampler_ = VK_NULL_HANDLE;
    setLayouts_.clear();
    textures_.clear();
    buffers_.clear();
    vertexBuffers_.clear();
}

// The pipeline that draws the picture and, when watching, the one for the
// depth pre-pass before it; filling the triangles or drawing their edges.
void Renderer::createPipelines(bool lines) {
    VkPipeline& main = lines ? linePipeline_ : pipeline_;
    VkPipeline& depth = lines ? lineDepthPipeline_ : depthPipeline_;
    if (twoPass_) {
        depth = createPipeline(fragmentModule_, VK_COMPARE_OP_LESS, true, false, lines);
        main = createPipeline(fragmentEarlyModule_, VK_COMPARE_OP_LESS_OR_EQUAL, false, true, lines);
    } else {
        main = createPipeline(fragmentModule_, VK_COMPARE_OP_LESS, true, true, lines);
    }
}

void Renderer::setShape(int slot, const float* rows) {
    if (!spyEnabled_.mapped) return;
    // Both passes over the mesh have to put it in the same place.
    for (Buffer* buffer : {&spyEnabled_, &spyDisabled_}) {
        SpyParams* params = (SpyParams*)buffer->mapped;
        params->shape = slot < 0 ? 0 : (uint32_t)slot + 1;
        if (slot >= 0) memcpy(params->shapeRows, rows, sizeof params->shapeRows);
    }
}

void Renderer::setShapeViews(const std::vector<ShapeView>& views) {
    shapeViewCount_ = 0;
    if (!program_.shapes || !spyEnabled_.mapped) return;
    const uint32_t layers = (uint32_t)program_.watches.size();
    uint32_t most = 0;
    for (auto& watch : program_.watches) most += watch.carried;
    for (const ShapeView& view : views) {
        const int slot = view.watch == kAsDrawn ? -1 : program_.shapeSlot(view.watch);
        if ((slot < 0 && view.watch != kAsDrawn) || shapeViewCount_ >= most + 1) continue;
        if (!shapePool_) {
            const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, most + 1},
                                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (most + 1) * 2}};
            VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            info.maxSets = most + 1;
            info.poolSizeCount = 2;
            info.pPoolSizes = sizes;
            check(vkCreateDescriptorPool(gpu_.device, &info, nullptr, &shapePool_), "creating a descriptor pool");
        }
        if (shapeViewCount_ == shapeTargets_.size()) {
            ShapeTarget target;
            target.color = gpu_.createImage(settings_.width, settings_.height, 1, colorFormat_,
                                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                VK_IMAGE_USAGE_SAMPLED_BIT,
                                            VK_IMAGE_ASPECT_COLOR_BIT, false);
            target.params = gpu_.createBuffer(sizeof(SpyParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool = shapePool_;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &setLayouts_[program_.spySet];
            check(vkAllocateDescriptorSets(gpu_.device, &allocate, &target.set), "allocating a descriptor set");
            // The watch images are bound because the layout has them; with
            // `enabled` 0 nothing is written to them.
            VkDescriptorBufferInfo bufferInfo{target.params.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo valuesInfo{VK_NULL_HANDLE, watchValues_.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo metaInfo{VK_NULL_HANDLE, watchMeta_.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet writes[3] = {};
            for (int i = 0; i < 3; i++) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = target.set;
                writes[i].dstBinding = (uint32_t)i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            }
            writes[0].pBufferInfo = &bufferInfo;
            writes[1].pImageInfo = &valuesInfo;
            writes[2].pImageInfo = &metaInfo;
            vkUpdateDescriptorSets(gpu_.device, 3, writes, 0, nullptr);
            shapeTargets_.push_back(target);
        }
        ShapeTarget& target = shapeTargets_[shapeViewCount_++];
        target.watch = view.watch;
        SpyParams params{0, layers, (uint32_t)(slot + 1), 0, {}};
        memcpy(params.shapeRows, view.rows, sizeof params.shapeRows);
        memcpy(target.params.mapped, &params, sizeof params);
    }
}

bool Renderer::setWireframe(bool on) {
    if (program_.grid() || (on && !gpu_.wireframe)) return false;
    if (on && !linePipeline_) createPipelines(true);
    wireframe_ = on;
    return true;
}

VkPipeline Renderer::createPipeline(VkShaderModule fragment, VkCompareOp depthCompare,
                                    bool depthWrite, bool colorWrite, bool lines) {
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    auto stage = [&](VkShaderStageFlagBits bit, VkShaderModule module) {
        VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage = bit;
        info.module = module;
        info.pName = "main";
        stages.push_back(info);
    };
    if (taskModule_) stage(VK_SHADER_STAGE_TASK_BIT_EXT, taskModule_);
    if (meshModule_) stage(VK_SHADER_STAGE_MESH_BIT_EXT, meshModule_);
    if (vertexModule_) stage(VK_SHADER_STAGE_VERTEX_BIT, vertexModule_);
    if (hullModule_) stage(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, hullModule_);
    if (domainModule_) stage(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, domainModule_);
    if (geometryModule_) stage(VK_SHADER_STAGE_GEOMETRY_BIT, geometryModule_);
    stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment);

    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = (uint32_t)vertexBindings_.size();
    vertexInput.pVertexBindingDescriptions = vertexBindings_.data();
    vertexInput.vertexAttributeDescriptionCount = (uint32_t)vertexAttributes_.size();
    vertexInput.pVertexAttributeDescriptions = vertexAttributes_.data();

    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    // With tessellation each triangle of the mesh is a patch for the hull shader.
    assembly.topology = hullModule_ ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineTessellationStateCreateInfo tessellation{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    tessellation.patchControlPoints = program_.patchPoints;

    VkViewport viewport{0, 0, (float)settings_.width, (float)settings_.height, 0, 1};
    VkRect2D scissor{{0, 0}, {settings_.width, settings_.height}};
    VkPipelineViewportStateCreateInfo viewportState{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewportState.viewportCount = 1;
    viewportState.pViewports = &viewport;
    viewportState.scissorCount = 1;
    viewportState.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = lines ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    raster.cullMode = settings_.cull == CullMode::Back    ? VK_CULL_MODE_BACK_BIT
                      : settings_.cull == CullMode::Front ? VK_CULL_MODE_FRONT_BIT
                                                          : VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1;

    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = depthWrite;
    depthStencil.depthCompareOp = depthCompare;
    // The pass after the depth pre-pass, which writes no depth, takes its
    // fragments a little nearer, so that the visible one passes even if a
    // driver puts it a bit further than the pre-pass did. Only surfaces
    // that touch the visible one can pass with it. The slope term covers
    // surfaces seen at a grazing angle, whose depth changes fast across a
    // pixel and so differs most.
    if (!depthWrite) {
        raster.depthBiasEnable = VK_TRUE;
        raster.depthBiasConstantFactor = -8;
        raster.depthBiasSlopeFactor = -0.5f;
    }

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask =
        colorWrite ? VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT
                   : 0;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttachment;

    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &colorFormat_;
    rendering.depthAttachmentFormat = kDepthFormat;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.pNext = &rendering;
    info.stageCount = (uint32_t)stages.size();
    info.pStages = stages.data();
    if (hullModule_) info.pTessellationState = &tessellation;
    // Neither means anything to a mesh shader.
    if (!meshModule_) {
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &assembly;
    }
    info.pViewportState = &viewportState;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthStencil;
    info.pColorBlendState = &blend;
    info.layout = pipelineLayout_;
    VkPipeline pipeline;
    check(vkCreateGraphicsPipelines(gpu_.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
          "creating the graphics pipeline");
    return pipeline;
}

void Renderer::createComputePipeline() {
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = computeModule_;
    info.stage.pName = "main";
    info.layout = pipelineLayout_;
    check(vkCreateComputePipelines(gpu_.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline_),
          "creating the compute pipeline");
}

// The shaders that trace rays, and the table that says which of them runs
// when: the ray generation shader, then the miss shaders, then a hit group
// for every pair of a closest hit and an any hit shader (see
// ShaderProgram::hitGroup).
void Renderer::createRayPipeline() {
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<uint32_t> misses, closests, anys;
    uint32_t generation = 0;
    for (auto& shader : program_.rayShaders) {
        rayModules_.push_back(createModule(gpu_, shader.spirv));
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.module = rayModules_.back();
        stage.pName = "main";
        const uint32_t index = (uint32_t)stages.size();
        switch (shader.stage) {
        case Stage::Miss:
            stage.stage = VK_SHADER_STAGE_MISS_BIT_KHR;
            misses.push_back(index);
            break;
        case Stage::ClosestHit:
            stage.stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
            closests.push_back(index);
            break;
        case Stage::AnyHit:
            stage.stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
            anys.push_back(index);
            break;
        default:
            stage.stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
            generation = index;
            break;
        }
        stages.push_back(stage);
    }

    std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups;
    auto group = [&](VkRayTracingShaderGroupTypeKHR type, uint32_t general, uint32_t closest, uint32_t any) {
        VkRayTracingShaderGroupCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        info.type = type;
        info.generalShader = general;
        info.closestHitShader = closest;
        info.anyHitShader = any;
        info.intersectionShader = VK_SHADER_UNUSED_KHR;
        groups.push_back(info);
    };
    const uint32_t none = VK_SHADER_UNUSED_KHR;
    group(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, generation, none, none);
    for (uint32_t miss : misses) group(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, miss, none, none);
    const uint32_t hitGroups = program_.hitGroupCount();
    for (uint32_t c = 0; c < std::max<size_t>(closests.size(), 1); c++)
        for (uint32_t a = 0; a <= anys.size(); a++)
            group(VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, none, closests.empty() ? none : closests[c],
                  a ? anys[a - 1] : none);

    VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    info.stageCount = (uint32_t)stages.size();
    info.pStages = stages.data();
    info.groupCount = (uint32_t)groups.size();
    info.pGroups = groups.data();
    info.maxPipelineRayRecursionDepth = rayDepth_;
    info.layout = pipelineLayout_;
    check(vkCreateRayTracingPipelinesKHR(gpu_.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline_),
          "creating the ray tracing pipeline");

    // The table: what the device calls each group, one after the other, in
    // three parts that each start where the device wants a part to start.
    const uint32_t handle = gpu_.rayHandleSize;
    auto roundUp = [](VkDeviceSize value, VkDeviceSize to) { return (value + to - 1) / to * to; };
    const VkDeviceSize stride = roundUp(handle, gpu_.rayHandleAlignment);
    const VkDeviceSize part = gpu_.rayTableAlignment;
    const VkDeviceSize missAt = roundUp(stride, part);
    const VkDeviceSize hitAt = missAt + roundUp(stride * misses.size(), part);
    const VkDeviceSize size = hitAt + roundUp(stride * hitGroups, part);
    std::vector<uint8_t> handles((size_t)handle * groups.size());
    check(vkGetRayTracingShaderGroupHandlesKHR(gpu_.device, pipeline_, 0, (uint32_t)groups.size(), handles.size(),
                                               handles.data()),
          "reading the shader group handles");
    // Room to start the table on an address the device takes.
    rayTable_ = gpu_.createBuffer(size + part, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    const VkDeviceAddress base = gpu_.address(rayTable_);
    const VkDeviceSize start = roundUp(base, part) - base;
    uint8_t* table = (uint8_t*)rayTable_.mapped + start;
    memset(rayTable_.mapped, 0, (size_t)(size + part));
    memcpy(table, handles.data(), handle);
    for (size_t i = 0; i < misses.size(); i++)
        memcpy(table + missAt + stride * i, handles.data() + (size_t)handle * (1 + i), handle);
    for (uint32_t i = 0; i < hitGroups; i++)
        memcpy(table + hitAt + stride * i, handles.data() + (size_t)handle * (1 + misses.size() + i), handle);
    rayGeneration_ = {base + start, stride, stride};
    rayMiss_ = {base + start + missAt, stride, stride * misses.size()};
    rayHit_ = {base + start + hitAt, stride, stride * hitGroups};
}

void Renderer::writeSamplerDescriptor(const ShaderParam& param, Wrap wrap) {
    VkDescriptorImageInfo imageInfo{wrap == Wrap::Clamp ? clampSampler_ : sampler_, VK_NULL_HANDLE,
                                    VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sets_[param.set];
    write.dstBinding = param.binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
}

void Renderer::setMeshGroups(uint32_t groups) {
    if (groups > gpu_.maxMeshGroups)
        throw GpuError("the pass would start " + std::to_string(groups) + " groups of its " +
                       (taskModule_ ? "task" : "mesh") + " shader; this device starts at most " +
                       std::to_string(gpu_.maxMeshGroups) + " in one draw");
    meshGroups_ = groups;
}

void Renderer::setBuffer(const std::string& name, const void* data, size_t bytes) {
    const ShaderParam* param = program_.findParam(name);
    if (!param || param->kind != ParamKind::Buffer)
        throw std::runtime_error("'" + name + "' is not a StructuredBuffer of the shader");
    vkDeviceWaitIdle(gpu_.device);
    Buffer& buffer = lists_[name];
    gpu_.destroy(buffer);
    buffer = gpu_.createBuffer(std::max<size_t>(bytes, 16), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (bytes) memcpy(buffer.mapped, data, bytes);
    VkDescriptorBufferInfo info{buffer.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sets_[param->set];
    write.dstBinding = param->binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
}

void Renderer::setRays(const std::string& name, VkAccelerationStructureKHR structure) {
    const ShaderParam* param = program_.findParam(name);
    if (!param || param->kind != ParamKind::Rays)
        throw std::runtime_error("'" + name + "' is not a RaytracingAccelerationStructure of the shader");
    VkWriteDescriptorSetAccelerationStructureKHR structures{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    structures.accelerationStructureCount = 1;
    structures.pAccelerationStructures = &structure;
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.pNext = &structures;
    write.dstSet = sets_[param->set];
    write.dstBinding = param->binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
    unplaced_.erase(name);
}

void Renderer::setSampler(const std::string& name, Wrap wrap) {
    const ShaderParam* param = program_.findParam(name);
    if (!param || param->kind != ParamKind::Sampler)
        throw GpuError("the shader has no SamplerState named '" + name + "'");
    writeSamplerDescriptor(*param, wrap);
}

void Renderer::writeTextureDescriptor(const ShaderParam& param, VkImageView view, Wrap wrap) {
    bool combined = param.kind == ParamKind::CombinedTexture;
    VkSampler sampler = wrap == Wrap::Clamp ? clampSampler_ : sampler_;
    VkDescriptorImageInfo imageInfo{combined ? sampler : VK_NULL_HANDLE, view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sets_[param.set];
    write.dstBinding = param.binding;
    write.descriptorCount = 1;
    write.descriptorType = combined ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                    : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(gpu_.device, 1, &write, 0, nullptr);
}

void Renderer::setUniform(const std::string& path, const std::vector<double>& values) {
    for (auto& bp : buffers_) {
        for (auto& f : bp.param->fields) {
            if (f.path != path) continue;
            if (values.size() != f.componentCount())
                throw GpuError("'" + path + "' is a " + f.typeName() + " and needs " +
                               std::to_string(f.componentCount()) + " values, but " +
                               std::to_string(values.size()) + " were given");
            uint8_t* base = bp.buffer.mapped ? (uint8_t*)bp.buffer.mapped : bp.bytes.data();
            size_t next = 0;
            for (uint32_t e = 0; e < f.count; e++)
                for (uint32_t r = 0; r < f.rows; r++)
                    for (uint32_t c = 0; c < f.cols; c++) {
                        // Vectors are a single row. Matrices store one row (or one
                        // column, when column-major) every matrixStride bytes.
                        uint32_t at = f.offset + e * f.stride;
                        if (f.rows > 1)
                            at += program_.columnMajor ? c * f.matrixStride + r * 4
                                                       : r * f.matrixStride + c * 4;
                        else
                            at += c * 4;
                        double v = values[next++];
                        if (f.scalar == ScalarKind::Float) {
                            float x = (float)v;
                            memcpy(base + at, &x, 4);
                        } else if (f.scalar == ScalarKind::Bool) {
                            uint32_t x = v != 0;
                            memcpy(base + at, &x, 4);
                        } else {
                            // A formula can give anything; keep the conversion defined.
                            if (std::isnan(v)) v = 0;
                            if (f.scalar == ScalarKind::Int) {
                                int32_t x = (int32_t)std::clamp(v, -2147483648.0, 2147483647.0);
                                memcpy(base + at, &x, 4);
                            } else {
                                // A negative number wraps around, as it does in a shader.
                                uint32_t x = (uint32_t)(int64_t)std::clamp(v, -2147483648.0, 4294967295.0);
                                memcpy(base + at, &x, 4);
                            }
                        }
                    }
            return;
        }
    }
    throw GpuError("the shader has no uniform named '" + path + "'");
}

void Renderer::setTexture(const std::string& name, const TextureData& texture, Wrap wrap) {
    const ShaderParam* param = program_.findParam(name);
    if (!param || (param->kind != ParamKind::Texture && param->kind != ParamKind::CombinedTexture))
        throw GpuError("the shader has no texture named '" + name + "'");
    Image image = uploadTexture(gpu_, texture);
    writeTextureDescriptor(*param, image.view, wrap);
    auto old = textures_.find(name);
    if (old != textures_.end()) gpu_.destroy(old->second);
    textures_[name] = image;
}

void Renderer::setTexture(const std::string& name, const Image& image, Wrap wrap) {
    const ShaderParam* param = program_.findParam(name);
    if (!param || (param->kind != ParamKind::Texture && param->kind != ParamKind::CombinedTexture))
        throw GpuError("the shader has no texture named '" + name + "'");
    // Every texture is sampled linearly for now.
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(gpu_.physical, image.format, &properties);
    if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
        throw GpuError("texture '" + name + "': this device cannot filter that pass output (" +
                       (image.aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? "depth" : "its colour format") +
                       ") linearly, which gpuspy's sampler needs");
    writeTextureDescriptor(*param, image.view, wrap);
    auto old = textures_.find(name);
    if (old != textures_.end()) {
        gpu_.destroy(old->second);
        textures_.erase(old);
    }
}

void Renderer::clearWatches(VkCommandBuffer cmd) {
    const uint32_t layers = (uint32_t)program_.watches.size();
    if (!layers) return;
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    for (Image* image : {&watchValues_, &watchMeta_}) {
        transition(cmd, *image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        transition(cmd, *image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    }
}

void Renderer::drawCompute(VkCommandBuffer cmd) {
    // The target starts each frame as the clear colour, like a drawn one:
    // the shader need not write every cell.
    VkClearColorValue clear{};
    memcpy(clear.float32, settings_.clearColor, sizeof(float) * 4);
    VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    transition(cmd, color_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    vkCmdClearColorImage(cmd, color_.image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &whole);
    transition(cmd, color_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    clearWatches(cmd);

    const VkPipelineBindPoint point = program_.traced() ? VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                                                        : VK_PIPELINE_BIND_POINT_COMPUTE;
    vkCmdBindPipeline(cmd, point, pipeline_);
    for (uint32_t i = 0; i < sets_.size(); i++)
        if (sets_[i]) vkCmdBindDescriptorSets(cmd, point, pipelineLayout_, i, 1, &sets_[i], 0, nullptr);
    if (spySetEnabled_)
        vkCmdBindDescriptorSets(cmd, point, pipelineLayout_, program_.spySet, 1, &spySetEnabled_, 0, nullptr);
    if (pushConstants_)
        for (auto& bp : buffers_)
            if (bp.param == pushConstants_)
                vkCmdPushConstants(cmd, pipelineLayout_, stages_, 0, (uint32_t)bp.bytes.size(), bp.bytes.data());
    if (program_.traced()) {
        // The ray generation shader, once for every cell.
        const VkStridedDeviceAddressRegionKHR callable{};
        vkCmdTraceRaysKHR(cmd, &rayGeneration_, &rayMiss_, &rayHit_, &callable, settings_.width, settings_.height, 1);
    } else {
        // One thread for every cell of the grid, in whole groups.
        vkCmdDispatch(cmd, groupsX(), groupsY(), 1);
    }

    if (!program_.watches.empty()) {
        transition(cmd, watchValues_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        transition(cmd, watchMeta_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    }
    transition(cmd, color_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void Renderer::draw(VkCommandBuffer cmd) {
    if (!unplaced_.empty())
        throw std::runtime_error("'" + *unplaced_.begin() + "' was not told what its rays can hit");
    if (program_.grid()) {
        drawCompute(cmd);
        return;
    }
    const uint32_t width = settings_.width, height = settings_.height;
    const bool watching = !program_.watches.empty();

    transition(cmd, color_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    transition(cmd, depth_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    clearWatches(cmd);

    VkRenderingAttachmentInfo colorAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colorAttachment.imageView = color_.view;
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    memcpy(colorAttachment.clearValue.color.float32, settings_.clearColor, sizeof(float) * 4);
    VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depthAttachment.imageView = depth_.view;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {1.0f, 0};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, {width, height}};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &colorAttachment;
    rendering.pDepthAttachment = &depthAttachment;

    // The mesh into `target`, with gpuspy's parameters as the two sets have
    // them: `first` for the pass that only fills in the depth, when there is
    // one, `second` for the one that shades.
    auto scene = [&](const Image& target, VkDescriptorSet first, VkDescriptorSet second) {
        colorAttachment.imageView = target.view;
        vkCmdBeginRendering(cmd, &rendering);

        for (uint32_t i = 0; i < vertexBuffers_.size(); i++) {
            VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cmd, i, 1, &vertexBuffers_[i].buffer, &offset);
        }
        if (indexBuffer_.buffer) vkCmdBindIndexBuffer(cmd, indexBuffer_.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < sets_.size(); i++)
            if (sets_[i])
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, i, 1,
                                        &sets_[i], 0, nullptr);
        if (pushConstants_)
            for (auto& bp : buffers_)
                if (bp.param == pushConstants_)
                    vkCmdPushConstants(cmd, pipelineLayout_, stages_, 0, (uint32_t)bp.bytes.size(),
                                       bp.bytes.data());

        auto draw = [&](VkPipeline pipeline, VkDescriptorSet spySet) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            if (spySet)
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_,
                                        program_.spySet, 1, &spySet, 0, nullptr);
            if (meshModule_) vkCmdDrawMeshTasksEXT(cmd, meshGroups_, 1, 1);
            else vkCmdDrawIndexed(cmd, indexCount_, 1, 0, 0, 0);
        };
        if (twoPass_) draw(wireframe_ ? lineDepthPipeline_ : depthPipeline_, first);
        draw(wireframe_ ? linePipeline_ : pipeline_, second);
        vkCmdEndRendering(cmd);
    };

    // The shape views first, each with the depth to itself; they leave the
    // watch images alone. Then the frame.
    for (size_t i = 0; i < shapeViewCount_; i++) {
        const ShapeTarget& target = shapeTargets_[i];
        transition(cmd, target.color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        scene(target.color, target.set, target.set);
        transition(cmd, target.color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    scene(color_, spySetDisabled_, spySetEnabled_);

    // Leave both targets readable as textures for the passes that follow,
    // and the watch images settled for whoever reads them next.
    if (watching) {
        transition(cmd, watchValues_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        transition(cmd, watchMeta_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    }
    transition(cmd, color_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition(cmd, depth_, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void Renderer::copyFrame(VkCommandBuffer cmd) {
    const uint32_t width = settings_.width, height = settings_.height;
    const uint32_t layers = (uint32_t)program_.watches.size();
    const bool watching = layers > 0;
    const uint32_t colorBytes = settings_.colorFormat == ColorFormat::Rgba32f ? 16 : 4;

    if (!colorReadback_.buffer)
        colorReadback_ = gpu_.createBuffer((VkDeviceSize)width * height * colorBytes,
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    if (watching && !valuesReadback_.buffer) {
        valuesReadback_ = gpu_.createBuffer((VkDeviceSize)width * height * layers * 16,
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        metaReadback_ = gpu_.createBuffer((VkDeviceSize)width * height * layers * 4,
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    }

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    transition(cmd, color_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    vkCmdCopyImageToBuffer(cmd, color_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           colorReadback_.buffer, 1, &region);
    transition(cmd, color_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (size_t i = 0; i < shapeViewCount_; i++) {
        ShapeTarget& target = shapeTargets_[i];
        if (!target.readback.buffer)
            target.readback = gpu_.createBuffer((VkDeviceSize)width * height * colorBytes,
                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        transition(cmd, target.color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(cmd, target.color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               target.readback.buffer, 1, &region);
        transition(cmd, target.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (watching) {
        region.imageSubresource.layerCount = layers;
        vkCmdCopyImageToBuffer(cmd, watchValues_.image, VK_IMAGE_LAYOUT_GENERAL,
                               valuesReadback_.buffer, 1, &region);
        vkCmdCopyImageToBuffer(cmd, watchMeta_.image, VK_IMAGE_LAYOUT_GENERAL,
                               metaReadback_.buffer, 1, &region);
    }
}

Frame Renderer::frame() {
    const uint32_t width = settings_.width, height = settings_.height;
    const uint32_t layers = (uint32_t)program_.watches.size();
    Frame frame;
    frame.width = width;
    frame.height = height;
    const size_t pixels = (size_t)width * height;
    if (settings_.colorFormat == ColorFormat::Rgba32f) {
        const float* src = (const float*)colorReadback_.mapped;
        frame.colorFloat.assign(src, src + pixels * 4);
    } else {
        const uint8_t* src = (const uint8_t*)colorReadback_.mapped;
        frame.color.assign(src, src + pixels * 4);
    }
    for (size_t i = 0; i < shapeViewCount_; i++) {
        if (!shapeTargets_[i].readback.mapped || shapeTargets_[i].watch == kAsDrawn) continue;
        Frame::Shape shape;
        shape.watch = shapeTargets_[i].watch;
        if (settings_.colorFormat == ColorFormat::Rgba32f) {
            const float* src = (const float*)shapeTargets_[i].readback.mapped;
            shape.colorFloat.assign(src, src + pixels * 4);
        } else {
            const uint8_t* src = (const uint8_t*)shapeTargets_[i].readback.mapped;
            shape.color.assign(src, src + pixels * 4);
        }
        frame.shapes.push_back(std::move(shape));
    }
    for (uint32_t layer = 0; layer < layers; layer++) {
        WatchResult result;
        result.watch = program_.watches[layer];
        const float* values = (const float*)valuesReadback_.mapped + (size_t)layer * pixels * 4;
        const uint32_t* meta = (const uint32_t*)metaReadback_.mapped + (size_t)layer * pixels;
        result.values.assign(values, values + pixels * 4);
        result.covered.resize(pixels);
        for (size_t i = 0; i < pixels; i++) {
            result.covered[i] = meta[i] != 0;
            if (meta[i] && result.kind == WatchKind::None) {
                result.kind = (WatchKind)(meta[i] >> 8);
                result.components = meta[i] & 0xff;
            }
        }
        frame.watches.push_back(std::move(result));
    }
    return frame;
}

void Renderer::copyPixel(VkCommandBuffer cmd, uint32_t x, uint32_t y) {
    const uint32_t layers = (uint32_t)program_.watches.size();
    probeInside_ = x < settings_.width && y < settings_.height;
    if (!probeInside_) return;

    // One pixel of the colour target, then one of every layer of both watch
    // images, each at its own place in a small buffer.
    const VkDeviceSize valuesAt = 16, metaAt = valuesAt + (VkDeviceSize)layers * 16;
    if (!probeReadback_.buffer)
        probeReadback_ = gpu_.createBuffer(metaAt + (VkDeviceSize)layers * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {(int32_t)x, (int32_t)y, 0};
    region.imageExtent = {1, 1, 1};
    transition(cmd, color_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    vkCmdCopyImageToBuffer(cmd, color_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, probeReadback_.buffer, 1,
                           &region);
    transition(cmd, color_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (layers) {
        region.imageSubresource.layerCount = layers;
        region.bufferOffset = valuesAt;
        vkCmdCopyImageToBuffer(cmd, watchValues_.image, VK_IMAGE_LAYOUT_GENERAL, probeReadback_.buffer, 1,
                               &region);
        region.bufferOffset = metaAt;
        vkCmdCopyImageToBuffer(cmd, watchMeta_.image, VK_IMAGE_LAYOUT_GENERAL, probeReadback_.buffer, 1,
                               &region);
    }
}

PixelProbe Renderer::pixel() {
    const uint32_t layers = (uint32_t)program_.watches.size();
    PixelProbe out;
    out.floatColor = settings_.colorFormat == ColorFormat::Rgba32f;
    out.values.assign((size_t)layers * 4, 0.0f);
    out.covered.assign(layers, 0);
    if (!probeInside_) return out;

    const size_t valuesAt = 16, metaAt = valuesAt + (size_t)layers * 16;
    const uint8_t* bytes = (const uint8_t*)probeReadback_.mapped;
    if (out.floatColor) memcpy(out.colorFloat, bytes, 16);
    else memcpy(out.color, bytes, 4);
    if (layers) {
        memcpy(out.values.data(), bytes + valuesAt, (size_t)layers * 16);
        for (uint32_t layer = 0; layer < layers; layer++) {
            uint32_t meta;
            memcpy(&meta, bytes + metaAt + (size_t)layer * 4, 4);
            out.covered[layer] = meta != 0;
        }
    }
    return out;
}

PixelProbe Renderer::probe(uint32_t x, uint32_t y) {
    gpu_.submit([&](VkCommandBuffer cmd) { copyPixel(cmd, x, y); });
    return pixel();
}

} // namespace gpuspy
