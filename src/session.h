// A project loaded and ready to render: its shaders compiled, its passes set
// up in order and every input connected. `run`, `live` and the preview window
// all drive one of these.
#pragma once
#include "capture.h"
#include "gpu.h"
#include "inspect.h"
#include "buffers.h"
#include "project.h"
#include "rays.h"
#include "shader.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gpuspy {

// What stays alive from one session to the next: the compiler, the Vulkan
// device and the inspector's shaders. Each is created the first time it is
// needed.
struct Host {
    Compiler compiler;
    GpuOptions gpuOptions;
    std::unique_ptr<Gpu> gpu;
    std::unique_ptr<Inspector> inspector; // after gpu, so that it goes first

    Gpu& device() {
        if (!gpu) gpu = std::make_unique<Gpu>(gpuOptions);
        return *gpu;
    }
    Inspector& inspect() {
        if (!inspector) inspector = std::make_unique<Inspector>(device(), compiler);
        return *inspector;
    }
};

// How much of each rendered frame a session brings to the CPU.
//   Full:    every pixel of the colour target and of every watch, each frame.
//            What `run` and `live` need to write captures.
//   Summary: only the statistics, computed on the GPU; frame.watches says
//            what each watch is but holds no pixels. For the preview window,
//            which shows pictures made on the GPU and reads single pixels.
enum class Readback { Full, Summary };

// Where the time of one Session::render() went, in milliseconds.
struct RenderTiming {
    // On the CPU, one after the other; together they are the whole call.
    double record = 0; // setting the inputs and recording the commands
    double wait = 0;   // from handing them to the GPU until it was done
    double read = 0;   // turning what came back into frames and statistics

    // On the GPU, inside `wait`. Only on devices with timestamps.
    bool gpu = false;
    std::vector<double> draw; // each pass, in the order they run
    double inspect = 0;       // the statistics (Summary) or copying every pixel (Full)
    double more = 0;          // what `more` added

    double total() const { return record + wait + read; }
    double gpuTotal() const;
    // Moves every number `weight` of the way towards `sample`; with weights
    // of 1, 1/2, 1/3, ... the result is the mean of the samples.
    void blend(const RenderTiming& sample, double weight);
};

// Receives what a session has to say while it is being set up.
struct Reporter {
    std::function<void(const std::string& line)> info;    // one line, no line break
    std::function<void(const std::string& text)> warning; // compiler output, may be several lines
};

// Where a uniform gets its value each frame.
struct UniformSource {
    std::string path;
    std::string builtin;        // "viewProj" and the like; empty for numbers
    const Pass* from = nullptr; // whose camera, model and size the built-in is computed from
    std::vector<double> numbers;
    std::vector<Formula> formulas; // empty, or one per number: those that are not empty
                                   // replace their number every frame
    bool colour = false;           // written as "#rrggbb"; the numbers are its linear values

    // The same every frame, so the window can let the user change it.
    bool constant() const { return builtin.empty() && formulas.empty(); }
    // What goes to the shader for one frame.
    std::vector<double> values(const FrameTime& time, const Pass& pass) const;
};

// What the rays traced through one RaytracingAccelerationStructure can hit.
struct SessionRays {
    std::string path;                   // the shader's name for it
    std::unique_ptr<RayScene> scene;
    std::vector<const Placed*> objects; // where each mesh is, asked again every frame
    std::vector<MeshData> meshes;       // the meshes themselves, for buffers that hold them
};

struct SessionPass {
    const Pass* pass = nullptr;
    std::vector<SessionRays> rays; // before the renderer, which has to go first
    std::unique_ptr<Renderer> renderer;
    std::vector<UniformSource> sources;
    std::map<std::string, std::string> textureNames;
    // The watch whose value the mesh is drawn at, as a place in the program's
    // list; -1 where the shader puts it. Changed with Session::setShape().
    int shape = -1;
    // The watches a picture of the mesh drawn there is made of with every
    // frame, when the session makes those (Session::shapePictures): the ones
    // declared with WATCH_SHAPE, until somebody says otherwise.
    std::vector<size_t> shapeViews;
    // Set by a frame that showed the shape's watch not to be a position, in
    // which case the mesh was drawn where the shader puts it after all.
    std::string shapeProblem;
    // The frame rendered last.
    Frame frame;
    std::vector<WatchStats> stats;
    CaptureInfo info;
};

// The lines `inspect` and a session print about a mesh.
std::vector<std::string> describeMesh(const std::string& name, const MeshData& mesh);
// The line they print about the grid a compute shader runs over.
std::string describeCompute(const ShaderProgram& program, uint32_t width, uint32_t height);
// The line about a pass whose shaders trace rays: which there are.
std::string describeRays(const ShaderProgram& program, uint32_t width, uint32_t height, uint32_t depth);
// The line about a pass that runs a mesh shader: its meshlets and its groups.
std::string describeMeshShader(const ShaderProgram& program, uint32_t meshlets, uint32_t maxVertices,
                               uint32_t maxTriangles, uint32_t groups);

class Session {
public:
    // Loads the project, compiles every shader and sets up the passes.
    // `frames` overrides the project's frame count unless it is 0. `files`
    // receives every file the result depends on, as far as loading got, so
    // that a failed load can still be retried when one of them changes.
    // `adjust`, when given, can change the project as it was read from its
    // file before anything is made from it.
    // Throws CompileError, GpuError or std::runtime_error.
    Session(Host& host, const std::string& projectPath, uint32_t frames,
            std::vector<std::string>& files, const Reporter& reporter, Readback readback = Readback::Full,
            const std::function<void(Project&)>& adjust = {});
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Project project;
    std::vector<SessionPass> passes; // in the order they run
    bool anyWatch = false;
    RenderTiming timing;             // of the frame rendered last

    // Changes how much render() brings to the CPU from the next frame on.
    void setReadback(Readback readback);

    // A timing of this session in words, a line for the CPU and, where the
    // device has timestamps, one for the GPU.
    std::vector<std::string> describeTiming(const RenderTiming& timing) const;

    FrameTime timeOf(uint32_t frame) const;

    // The watches of a pass the mesh can be drawn at, as places in its
    // program's list: positions watched in its vertex or its domain shader. A
    // watch the last frame showed to be something else than a float2, float3
    // or float4 is left out.
    std::vector<size_t> shapesOf(size_t pass) const;
    // Has every pass draw, next to each frame, its mesh where each of the
    // watches in its `shapeViews` puts it: Renderer::shapeViewImage() on the
    // GPU, and Frame::shapes when the frame is brought to the CPU. Each is
    // seen with the pass's `shapeCamera`.
    bool shapePictures = false;
    // Draws the mesh of a pass where the watch of that name puts it, from the
    // next frame on; "" for where the shader does. Throws std::runtime_error
    // saying why if the watch cannot be a shape.
    void setShape(size_t pass, const std::string& watch);

    // Renders every pass for one frame and fills in each pass's frame, stats
    // and info. Any frame can be rendered at any time; a frame depends only on
    // its number. Returns the trigger that fired ("CAPTURE_IF(x)", with the
    // pass name in front when the project has a pass list), or "" if none did.
    //
    // The frame goes to the GPU in one submit, which is waited for once.
    // `more` can add commands to it that run after every pass has drawn.
    std::string render(uint32_t frame, const std::function<void(VkCommandBuffer)>& more = {});

    // Brings every pixel of the frame rendered last to the CPU and computes
    // the statistics from them, as a Full session does each frame. For a
    // Summary session that is asked to save a capture.
    void readAll();

private:
    Host* host_ = nullptr;
    Gpu* gpu_ = nullptr;
    Inspector* inspector_ = nullptr; // set for Summary sessions
    Readback readback_ = Readback::Full;
    std::unique_ptr<GpuTimer> timer_;
};

} // namespace gpuspy
