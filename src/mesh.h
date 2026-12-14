// Meshes, built in or loaded from a file. Each mesh is a set of named
// per-vertex streams of floats.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace gpuspy {

struct MeshStream {
    std::string name;        // position, normal, uv, uv1, tangent, color
    uint32_t components = 0; // floats per vertex
    std::vector<float> data;
};

struct MeshData {
    std::vector<MeshStream> streams;
    std::vector<uint32_t> indices;
    uint32_t vertexCount = 0;
    std::vector<std::string> notes; // what a loader had to make up or leave out

    const MeshStream* find(const std::string& name) const;
    std::string streamNames() const;
};

// "sphere", "cube", "quad" (unit-ish shapes around the origin, counter-clockwise
// front faces) or "fullscreen" (one triangle already in clip space).
// Throws std::runtime_error for an unknown name.
MeshData makeMesh(const std::string& name);

// True for names that are mesh files (.obj, .gltf, .glb) rather than built-ins.
bool isMeshFile(const std::string& name);

// Loads a .obj, .gltf or .glb file as one mesh: every triangle of the file,
// with glTF node transforms applied. The result always has position, normal,
// uv, tangent and color (computed or filled in when the file lacks them, see
// `notes`) and uv1 when the file has a second uv set. Front faces are
// counter-clockwise and uv (0,0) is the top-left of the image.
// Throws std::runtime_error naming the file and the problem.
MeshData loadMesh(const std::string& file);

// Moves the mesh to the origin and scales it to fit a sphere of radius 1, the
// size of the built-in meshes. Returns the scale that was applied.
float fitToUnitSphere(MeshData& mesh);

// Maps a shader vertex input to a stream name by its semantic or field name
// ("POSITION", "inPos", "TEXCOORD1", ...). Returns "" when nothing matches.
std::string guessStream(const std::string& fieldName, const std::string& semantic,
                        uint32_t semanticIndex = 0);

} // namespace gpuspy
