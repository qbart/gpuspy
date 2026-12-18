// Compiles a Slang shader to SPIR-V and describes everything the host has to
// provide to run it: uniform values, textures, vertex attributes, and the
// watches declared with the gpuspy.slang macros.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpuspy {

struct CompileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class ScalarKind { Float, Int, Uint, Bool };

// A scalar, vector or matrix inside a uniform buffer or the push constants.
struct UniformField {
    std::string path;        // e.g. "camera.viewProj"
    uint32_t offset = 0;     // bytes from the start of the buffer
    ScalarKind scalar = ScalarKind::Float;
    uint32_t rows = 1;       // 1 for scalars and vectors
    uint32_t cols = 1;       // component count for vectors
    uint32_t count = 1;      // array length, 1 when not an array
    uint32_t stride = 0;     // bytes between array elements
    uint32_t matrixStride = 0; // bytes between matrix rows (or columns when column-major)

    uint32_t componentCount() const { return rows * cols * count; }
    std::string typeName() const;
};

enum class ParamKind {
    UniformBuffer,   // ConstantBuffer<T>
    PushConstants,   // [[vk::push_constant]] T
    Texture,         // Texture2D
    Sampler,         // SamplerState
    CombinedTexture, // Sampler2D
    StorageImage,    // RWTexture2D of floats: what a compute shader writes its picture to
    Rays,            // RaytracingAccelerationStructure: what the rays of a shader can hit
    Buffer,          // StructuredBuffer<T>: a list of values gpuspy fills in
    Unsupported,
};

struct ShaderParam {
    std::string name;
    ParamKind kind = ParamKind::Unsupported;
    std::string typeName;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t size = 0;                // bytes, for buffers
    std::vector<UniformField> fields; // for buffers
    std::string imageFormat;          // storage images: the [format("...")] given, "" if none
    uint32_t stride = 0;                     // buffers of values: bytes from one element to the next
    std::vector<UniformField> elementFields; // and where the fields of one element are in it
    uint32_t elementComponents() const;      // how many numbers one element holds
};

struct VertexInput {
    std::string name;      // field name in the shader, e.g. "position"
    std::string semantic;  // HLSL-style semantic if one was given, e.g. "POSITION"
    uint32_t semanticIndex = 0;
    uint32_t location = 0;
    ScalarKind scalar = ScalarKind::Float;
    uint32_t components = 1;
};

// The stages a shader can have, in the order they run.
enum class Stage : uint32_t {
    Vertex, Hull, Domain, Geometry, Task, Mesh, Fragment, Compute,
    RayGeneration, Miss, ClosestHit, AnyHit, // the shaders that trace rays between them
    Count
};
const char* stageName(Stage stage);

struct Watch {
    std::string name;  // the watched expression, or the name given to WATCH_AS
    uint32_t line = 0;
    bool trigger = false; // declared with CAPTURE_IF
    uint32_t hash = 0;
    uint32_t layer = 0;   // layer of the watch images this value is written to
    uint32_t stages = 0;  // bit (1 << stage) for every stage that reaches the watch
    // Reached from the last stage before the fragment shader (the vertex
    // shader, or the domain shader when there is one): the value goes to the
    // pixels as more outputs of that stage. With `carried` and the fragment
    // stage both, a pixel has the fragment shader's value where that ran the
    // watch.
    bool carried = false;
    // Declared with WATCH_SHAPE: a position, which the mesh is also shown
    // drawn at. `perVertex` when with WATCH_SHAPE_AT, which says which vertex
    // of a mesh shader the position is of.
    bool shape = false;
    bool perVertex = false;

    bool in(Stage stage) const { return stages & (1u << (uint32_t)stage); }
    // Where the watch runs: "vertex", "fragment", "vertex and fragment" (a
    // function both call), "compute", or "none" when nothing reaches it.
    std::string stage() const;
};

// One of the shaders that trace rays between them.
struct RayShader {
    std::string name; // of its entry point
    Stage stage = Stage::RayGeneration;
    std::vector<uint32_t> spirv;
};

// Either a vertex and a fragment shader that draw a mesh, with a hull and a
// domain shader between them if it is tessellated, or a compute shader that
// runs over a grid, or shaders that trace a ray for each cell of one.
struct ShaderProgram {
    std::string path;
    std::vector<uint32_t> vertexSpirv;
    std::vector<uint32_t> fragmentSpirv;
    std::vector<uint32_t> hullSpirv, domainSpirv; // both or neither
    bool tessellated() const { return !hullSpirv.empty(); }
    // A mesh shader stands in for the vertex shader and the stages after it,
    // with a task shader in front if there is one.
    std::vector<uint32_t> meshSpirv, taskSpirv;
    bool meshed() const { return !meshSpirv.empty(); }
    uint32_t meshVertices = 0, meshPrimitives = 0; // the most one run of the mesh shader hands on
    uint32_t groupThreads = 1;          // threads in a group of the first of the two stages
    std::vector<uint32_t> geometrySpirv; // set when there is a geometry shader
    bool geometry() const { return !geometrySpirv.empty(); }
    std::string geometryInput;          // what it takes: "triangle", "line", "point", ...
    uint32_t geometryVertices = 0;      // its [maxvertexcount]
    uint32_t patchPoints = 3;           // control points of a patch the hull shader takes
    std::string patchDomain;            // "tri", "quad" or "isoline"
    Stage carrier = Stage::Vertex;      // the stage whose outputs go to the fragment shader
    std::vector<uint32_t> computeSpirv; // set instead of the two above for a compute shader
    uint32_t threads[3] = {1, 1, 1};    // its [numthreads]
    bool compute() const { return !computeSpirv.empty(); }
    // Set instead of all the above for shaders that trace rays: the ray
    // generation shader first, then the miss shaders, the closest hit and
    // the any hit ones, each kind in the order of the file.
    std::vector<RayShader> rayShaders;
    bool traced() const { return !rayShaders.empty(); }
    // Fills a picture cell by cell rather than drawing a mesh into it.
    bool grid() const { return compute() || traced(); }
    std::vector<std::string> rayShaderNames(Stage stage) const;
    // Which shaders run for what a ray hits is a "hit group": a closest hit
    // and an any hit shader, either of which can be missing. There is one for
    // every pair the shader allows, and this is the number of the one with
    // the two named ("" for the first closest hit shader, and for no any hit
    // shader). Throws std::runtime_error for a name the shader does not have.
    uint32_t hitGroup(const std::string& closest, const std::string& any) const;
    uint32_t hitGroupCount() const;
    bool rayQuery = false;      // some stage traces rays inside itself
    bool positionFetch = false; // some stage asks for the corners of the triangles its rays hit
    std::vector<ShaderParam> params;
    std::vector<VertexInput> vertexInputs;
    std::vector<Watch> watches;
    uint32_t spySet = 0;           // descriptor set of the watch images, if there are watches
    uint32_t colorOutputCount = 0;
    uint32_t varyingLocations = 0; // locations the carrier stage outputs to, those that
                                   // carry its watches included
    // The mesh can be drawn where a watch puts it (a shape): the carrier is a
    // vertex or a domain shader whose SV_Position gpuspy found.
    bool shapes = false;
    // The number the carrier has for a watch that can be a shape, -1 if it
    // cannot: not watched in the carrier, a CAPTURE_IF, or in a mesh shader
    // without the vertex it is of (WATCH_SHAPE_AT).
    int shapeSlot(size_t watch) const;
    bool columnMajor = false;
    std::vector<std::string> dependencies; // every source file the shader was built from
    std::string warnings;                  // compiler output of a successful build, if any

    const ShaderParam* findParam(const std::string& name) const;
};

// Which Slang this gpuspy compiles with, as Slang names itself: "2026.22".
std::string slangVersion();

struct CompileOptions {
    bool columnMajor = false;              // matrix layout in buffers
    std::vector<std::string> searchPaths;  // extra #include / import directories
};

class Compiler {
public:
    Compiler();
    ~Compiler();
    Compiler(const Compiler&) = delete;
    Compiler& operator=(const Compiler&) = delete;

    // Throws CompileError carrying the compiler diagnostics.
    ShaderProgram compile(const std::string& path, const CompileOptions& options = {});

    // Compiles compute entry points of one file to SPIR-V, one module per
    // name, in the order given. For gpuspy's own shaders: no watches, no
    // reflection. Throws CompileError.
    std::vector<std::vector<uint32_t>> compileCompute(const std::string& path,
                                                      const std::vector<std::string>& entries);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace gpuspy
