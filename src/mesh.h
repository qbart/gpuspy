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

// A built-in shape and how it is made. Shapes sit around the origin with
// counter-clockwise front faces and uv (0,0) at the top-left of each face.
//   sphere      `radius`; `segments` around it and from pole to pole
//   cube        `size` along x, y and z; `segments` along each; six faces of
//               their own, each with the whole uv range
//   plane       flat on the ground, facing up (+Y): `size` along x and z,
//               `segments` along each; u runs along +X, v along +Z
//   quad        the same standing up, facing +Z: `size` along x and y
//   fullscreen  one triangle already in clip space; nothing to set
struct MeshShape {
    std::string shape = "sphere";
    float size[3] = {2, 2, 2};
    float radius = 1;
    uint32_t segments[3] = {0, 0, 0}; // 0: the shape's own (sphere 64 and 32, others 1)
    float uvScale[2] = {1, 1};        // how often a texture repeats across a face

    // "plane 8x8 in 200x200 segments": the shape with what was set about it.
    std::string describe() const;
};

// The names a shape can have.
const std::vector<std::string>& shapeNames();

// Throws std::runtime_error for an unknown shape, or one with more vertices
// than kMaxShapeVertices.
MeshData makeMesh(const MeshShape& shape);
constexpr uint32_t kMaxShapeVertices = 4000000;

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
// size the built-in shapes have unless told otherwise. Returns the scale that was applied.
float fitToUnitSphere(MeshData& mesh);

// A mesh cut into pieces small enough for a mesh shader to hand on in one go.
struct Meshlets {
    // Eight numbers for each: the first of its vertices in `vertices` and how
    // many, the first of its triangles in `triangles` and how many, then a
    // sphere around it: the centre and the radius.
    std::vector<double> ranges;
    std::vector<uint32_t> vertices;  // for each vertex of each meshlet, which of the mesh's it is
    std::vector<uint32_t> triangles; // for each triangle of each meshlet, its corners as places among
                                     // the meshlet's own vertices: a | b << 8 | c << 16
    uint32_t count() const { return (uint32_t)(ranges.size() / 8); }
};

// Takes the triangles so that neighbours come one after the other and starts
// a new meshlet whenever the next would not fit. At most 256 vertices each.
Meshlets buildMeshlets(const MeshData& mesh, uint32_t maxVertices = 64, uint32_t maxTriangles = 124);

// Maps a shader vertex input to a stream name by its semantic or field name
// ("POSITION", "inPos", "TEXCOORD1", ...). Returns "" when nothing matches.
std::string guessStream(const std::string& fieldName, const std::string& semantic,
                        uint32_t semanticIndex = 0);

} // namespace gpuspy
