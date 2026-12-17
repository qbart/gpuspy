#include "rays.h"

#include <algorithm>
#include <cstring>

namespace gpuspy {

namespace {

const VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

VkAccelerationStructureBuildSizesInfoKHR sizesOf(Gpu& gpu, const VkAccelerationStructureBuildGeometryInfoKHR& build,
                                                 uint32_t primitives) {
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build,
                                            &primitives, &sizes);
    return sizes;
}

} // namespace

RayScene::Level RayScene::create(VkAccelerationStructureTypeKHR type, VkDeviceSize size) {
    Level level;
    level.storage = gpu_.createDeviceBuffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureCreateInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    info.buffer = level.storage.buffer;
    info.size = size;
    info.type = type;
    check(vkCreateAccelerationStructureKHR(gpu_.device, &info, nullptr, &level.structure),
          "creating an acceleration structure");
    return level;
}

// Memory a build works in. Its address has to be a multiple of what the
// device says, which a buffer's start need not be, hence the room to spare.
Buffer RayScene::scratch(VkDeviceSize size, VkDeviceAddress& address) {
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limits{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &limits;
    vkGetPhysicalDeviceProperties2(gpu_.physical, &properties);
    const VkDeviceSize alignment = std::max<VkDeviceSize>(limits.minAccelerationStructureScratchOffsetAlignment, 1);
    Buffer buffer = gpu_.createDeviceBuffer(size + alignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    address = (gpu_.address(buffer) + alignment - 1) / alignment * alignment;
    return buffer;
}

VkAccelerationStructureGeometryKHR RayScene::instancesGeometry() const {
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.data.deviceAddress = instancesAddress_;
    return geometry;
}

RayScene::RayScene(Gpu& gpu, const std::vector<const MeshData*>& meshes) : gpu_(gpu) {
    if (!gpu_.accelerationStructures)
        throw GpuError("this device (" + gpu_.deviceName + ") cannot trace rays: it has no acceleration "
                       "structures");
    try {
        // The meshes first, one structure each, all built in one go.
        struct Pending {
            VkAccelerationStructureGeometryKHR geometry;
            VkAccelerationStructureBuildGeometryInfoKHR build;
            VkAccelerationStructureBuildRangeInfoKHR range;
            Buffer scratch;
        };
        std::vector<Pending> pending(meshes.size());
        for (size_t i = 0; i < meshes.size(); i++) {
            const MeshData& mesh = *meshes[i];
            const MeshStream* position = mesh.find("position");
            if (!position || mesh.vertexCount == 0 || mesh.indices.size() < 3)
                throw GpuError("a mesh without triangles cannot be put where rays can hit it");

            // Positions as three floats each, whatever the mesh keeps.
            Buffer vertices = gpu_.createBuffer((VkDeviceSize)mesh.vertexCount * 12, kBuildInput);
            float* out = (float*)vertices.mapped;
            for (uint32_t v = 0; v < mesh.vertexCount; v++)
                for (uint32_t c = 0; c < 3; c++)
                    out[v * 3 + c] = c < position->components ? position->data[(size_t)v * position->components + c] : 0;
            Buffer indices = gpu_.createBuffer(mesh.indices.size() * sizeof(uint32_t), kBuildInput);
            memcpy(indices.mapped, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));

            Pending& p = pending[i];
            p.geometry = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            p.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            p.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
            auto& triangles = p.geometry.geometry.triangles;
            triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            triangles.vertexData.deviceAddress = gpu_.address(vertices);
            triangles.vertexStride = 12;
            triangles.maxVertex = mesh.vertexCount - 1;
            triangles.indexType = VK_INDEX_TYPE_UINT32;
            triangles.indexData.deviceAddress = gpu_.address(indices);
            inputs_.push_back(vertices);
            inputs_.push_back(indices);

            const uint32_t count = (uint32_t)(mesh.indices.size() / 3);
            triangles_ += count;
            p.build = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            p.build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            p.build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            // What lets a ray ask for the corners of the triangle it hit.
            if (gpu_.positionFetch) p.build.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
            p.build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            p.build.geometryCount = 1;
            p.build.pGeometries = &p.geometry;
            const auto sizes = sizesOf(gpu_, p.build, count);
            bottoms_.push_back(create(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize));
            p.build.dstAccelerationStructure = bottoms_.back().structure;
            VkDeviceAddress address = 0;
            p.scratch = scratch(sizes.buildScratchSize, address);
            inputs_.push_back(p.scratch); // freed with the rest below
            p.build.scratchData.deviceAddress = address;
            p.range = {count, 0, 0, 0};
        }
        // The addresses of the geometries are taken only now that `pending`
        // no longer moves.
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
        for (auto& p : pending) {
            p.build.pGeometries = &p.geometry;
            builds.push_back(p.build);
            ranges.push_back(&p.range);
        }
        if (!builds.empty())
            gpu_.submit([&](VkCommandBuffer cmd) {
                vkCmdBuildAccelerationStructuresKHR(cmd, (uint32_t)builds.size(), builds.data(), ranges.data());
            });
        // A structure keeps what it needs of the triangles; the buffers they
        // were read from and built in can go.
        for (auto& buffer : inputs_) gpu_.destroy(buffer);
        inputs_.clear();

        // Then the list of where each one is, which is rebuilt when they move.
        const uint32_t count = (uint32_t)meshes.size();
        instances_ = gpu_.createBuffer(std::max<VkDeviceSize>(count, 1) * sizeof(VkAccelerationStructureInstanceKHR),
                                       kBuildInput);
        instancesAddress_ = gpu_.address(instances_);
        VkAccelerationStructureGeometryKHR geometry = instancesGeometry();
        VkAccelerationStructureBuildGeometryInfoKHR build{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geometry;
        const auto sizes = sizesOf(gpu_, build, count);
        top_ = create(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, sizes.accelerationStructureSize);
        topScratch_ = scratch(sizes.buildScratchSize, topScratchAddress_);
        place(std::vector<Mat4>(count));
    } catch (...) {
        this->~RayScene();
        throw;
    }
}

RayScene::~RayScene() {
    vkDeviceWaitIdle(gpu_.device);
    for (auto& buffer : inputs_) gpu_.destroy(buffer);
    inputs_.clear();
    for (Level* level : {&top_}) {
        if (level->structure) vkDestroyAccelerationStructureKHR(gpu_.device, level->structure, nullptr);
        level->structure = VK_NULL_HANDLE;
        gpu_.destroy(level->storage);
    }
    for (auto& level : bottoms_) {
        if (level.structure) vkDestroyAccelerationStructureKHR(gpu_.device, level.structure, nullptr);
        gpu_.destroy(level.storage);
    }
    bottoms_.clear();
    gpu_.destroy(instances_);
    gpu_.destroy(topScratch_);
}

void RayScene::setHits(const std::vector<RayHit>& hits) {
    if (hits.size() != bottoms_.size()) throw GpuError("one hit group for every mesh the rays can hit, please");
    hits_ = hits;
    dirty_ = true;
    placed_.clear(); // the next place() writes the instances again
}

void RayScene::place(const std::vector<Mat4>& transforms) {
    if (transforms.size() != bottoms_.size()) throw GpuError("one place for every mesh the rays can hit, please");
    if (!dirty_ && placed_.size() == transforms.size() &&
        (transforms.empty() || !memcmp(placed_.data(), transforms.data(), transforms.size() * sizeof(Mat4))))
        return;
    placed_ = transforms;
    dirty_ = true;
    auto* out = (VkAccelerationStructureInstanceKHR*)instances_.mapped;
    for (size_t i = 0; i < transforms.size(); i++) {
        VkAccelerationStructureInstanceKHR instance{};
        // The top three rows of the matrix, row by row.
        memcpy(instance.transform.matrix, transforms[i].m, sizeof instance.transform.matrix);
        instance.instanceCustomIndex = (uint32_t)i;
        instance.mask = 0xff;
        // Rays hit a triangle from either side; a shader that wants only
        // the front asks for that in its ray flags.
        instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        if (i < hits_.size()) {
            instance.instanceShaderBindingTableRecordOffset = hits_[i].group;
            if (!hits_[i].opaque) instance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
        }
        VkAccelerationStructureDeviceAddressInfoKHR info{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        info.accelerationStructure = bottoms_[i].structure;
        instance.accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(gpu_.device, &info);
        out[i] = instance;
    }
}

void RayScene::build(VkCommandBuffer cmd) {
    if (!dirty_) return;
    dirty_ = false;
    VkAccelerationStructureGeometryKHR geometry = instancesGeometry();
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.dstAccelerationStructure = top_.structure;
    build.scratchData.deviceAddress = topScratchAddress_;
    VkAccelerationStructureBuildRangeInfoKHR range{(uint32_t)bottoms_.size(), 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &ranges);

    // What is drawn next reads the structure the build wrote.
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

} // namespace gpuspy
