// A project loaded and ready to render: its shaders compiled, its passes set
// up in order and every input connected. `run`, `live` and the preview window
// all drive one of these.
#pragma once
#include "capture.h"
#include "gpu.h"
#include "project.h"
#include "shader.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gpuspy {

// What stays alive from one session to the next: the compiler and the Vulkan
// device. The device is created the first time it is needed.
struct Host {
    Compiler compiler;
    GpuOptions gpuOptions;
    std::unique_ptr<Gpu> gpu;

    Gpu& device() {
        if (!gpu) gpu = std::make_unique<Gpu>(gpuOptions);
        return *gpu;
    }
};

// Receives what a session has to say while it is being set up.
struct Reporter {
    std::function<void(const std::string& line)> info;    // one line, no line break
    std::function<void(const std::string& text)> warning; // compiler output, may be several lines
};

// Where a uniform gets its value each frame.
struct UniformSource {
    std::string path;
    std::string builtin;        // empty for constants
    const Pass* from = nullptr; // whose camera, model and size the built-in is computed from
    std::vector<double> numbers;
};

struct SessionPass {
    const Pass* pass = nullptr;
    std::unique_ptr<Renderer> renderer;
    std::vector<UniformSource> sources;
    std::map<std::string, std::string> textureNames;
    // The frame rendered last.
    Frame frame;
    std::vector<WatchStats> stats;
    CaptureInfo info;
};

// The lines `inspect` and a session print about a mesh.
std::vector<std::string> describeMesh(const std::string& name, const MeshData& mesh);

class Session {
public:
    // Loads the project, compiles every shader and sets up the passes.
    // `frames` overrides the project's frame count unless it is 0. `files`
    // receives every file the result depends on, as far as loading got, so
    // that a failed load can still be retried when one of them changes.
    // Throws CompileError, GpuError or std::runtime_error.
    Session(Host& host, const std::string& projectPath, uint32_t frames,
            std::vector<std::string>& files, const Reporter& reporter);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Project project;
    std::vector<SessionPass> passes; // in the order they run
    bool anyWatch = false;

    FrameTime timeOf(uint32_t frame) const;

    // Renders every pass for one frame and fills in each pass's frame, stats
    // and info. Any frame can be rendered at any time; a frame depends only on
    // its number. Returns the trigger that fired ("CAPTURE_IF(x)", with the
    // pass name in front when the project has a pass list), or "" if none did.
    std::string render(uint32_t frame);

private:
    Gpu* gpu_ = nullptr;
};

} // namespace gpuspy
