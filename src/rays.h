// What the rays of a shader can hit: an acceleration structure made of meshes,
// each placed by a matrix. It is what a RaytracingAccelerationStructure in a
// shader is given.
#pragma once
#include "gpu.h"
#include "mesh.h"
#include "vecmath.h"

#include <vector>

namespace gpuspy {

// Which shaders run for a mesh when shaders of their own trace the rays.
struct RayHit {
    uint32_t group = 0;  // its hit group, see ShaderProgram::hitGroup
    bool opaque = true;  // false: an any hit shader gets a say in every hit
};

class RayScene {
public:
    // Builds the triangles of every mesh into a structure of its own. A mesh
    // is found by a ray under its place in the list: the instance index.
    RayScene(Gpu& gpu, const std::vector<const MeshData*>& meshes);
    ~RayScene();
    RayScene(const RayScene&) = delete;
    RayScene& operator=(const RayScene&) = delete;

    // Where each mesh is, as its model matrix.
    void place(const std::vector<Mat4>& transforms);
    // What a hit of each mesh runs. Without this every mesh is opaque and in
    // group 0, which is also all a ray query knows of.
    void setHits(const std::vector<RayHit>& hits);
    // Records what it takes to make the structure agree with the last
    // place(): nothing when no mesh has moved since the last build.
    void build(VkCommandBuffer cmd);

    VkAccelerationStructureKHR structure() const { return top_.structure; }
    size_t objects() const { return bottoms_.size(); }
    uint64_t triangles() const { return triangles_; }

private:
    struct Level {
        VkAccelerationStructureKHR structure = VK_NULL_HANDLE;
        Buffer storage;
    };
    Level create(VkAccelerationStructureTypeKHR type, VkDeviceSize size);
    Buffer scratch(VkDeviceSize size, VkDeviceAddress& address);
    VkAccelerationStructureGeometryKHR instancesGeometry() const;

    Gpu& gpu_;
    std::vector<Level> bottoms_; // one per mesh
    std::vector<Buffer> inputs_; // their vertices and indices, kept for as long as they are
    Level top_;
    Buffer instances_, topScratch_;
    VkDeviceAddress instancesAddress_ = 0, topScratchAddress_ = 0;
    std::vector<Mat4> placed_;
    std::vector<RayHit> hits_;
    bool dirty_ = true;
    uint64_t triangles_ = 0;
};

} // namespace gpuspy
