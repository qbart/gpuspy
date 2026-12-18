// gpuspy command line: run a shader project headlessly and capture what it watches.
#include "capture.h"
#include "gpu.h"
#include "mesh.h"
#include "platform.h"
#include "project.h"
#include "filewatch.h"
#include "renderer.h"
#include "session.h"
#include "shader.h"
#ifdef GPUSPY_HAS_VIEW
#include "view.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <thread>

using namespace gpuspy;

namespace {

const char* kUsage =
    "usage:\n"
    "  gpuspy new <directory>\n"
    "      Create a starter project there: a shader and its project file.\n"
    "  gpuspy inspect <shader.slang | project.json>\n"
    "      List the inputs a shader needs and the values it watches.\n"
    "  gpuspy run <project.json> [options]\n"
    "      Render the project and capture the watched values.\n"
    "  gpuspy live <project.json> [options]\n"
    "      Like run, then run again whenever the shader, a file it includes,\n"
    "      the project file or one of its textures changes. Ctrl+C stops it.\n"
    "  gpuspy view <project.json> [options]\n"
    "      Open a window that plays the project, shows every pass and every\n"
    "      watch, reads the values under the mouse and reloads on change.\n"
    "  gpuspy check <project.json> [options]\n"
    "      Compare the statistics, pictures and pixel values the window gets\n"
    "      from the GPU with the same computed on the CPU, then print how\n"
    "      long a frame takes and where the time goes. For trying a new GPU\n"
    "      or driver; exits with 1 if GPU and CPU disagree.\n"
    "options for run, live and view:\n"
    "      --out <dir>      where to write captures (default: gpuspy-out)\n"
    "      --frames <n>     number of frames to run (run and live only;\n"
    "                       overrides the project)\n"
    "      --scale <n>      size of the interface (view only), 1 for a\n"
    "                       standard-density screen, for this run only. The\n"
    "                       default comes from the desktop. Ctrl + and Ctrl -\n"
    "                       change it while running and are remembered.\n"
    "      --device <name>  use the Vulkan device whose name contains <name>\n"
    "      --validate       enable the Vulkan validation layer\n"
    "  gpuspy --version\n"
    "      Print which gpuspy this is.\n";

bool endsWith(const std::string& s, const char* suffix) {
    size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// Formats one value per component; "-" where the component had no finite value.
template <typename T> std::string joined(const T* v, const bool* valid, uint32_t n) {
    std::string out;
    char text[32];
    for (uint32_t i = 0; i < n; i++) {
        if (valid[i]) snprintf(text, sizeof text, "%.4g", (double)v[i]);
        else snprintf(text, sizeof text, "-");
        out += (i ? " " : "") + std::string(text);
    }
    return out;
}

const char* kindLabel(ParamKind kind) {
    switch (kind) {
    case ParamKind::UniformBuffer: return "uniform buffer";
    case ParamKind::PushConstants: return "push constants";
    case ParamKind::Texture: return "Texture2D";
    case ParamKind::Sampler: return "SamplerState";
    case ParamKind::CombinedTexture: return "Sampler2D";
    case ParamKind::StorageImage: return "RWTexture2D";
    case ParamKind::Rays: return "RaytracingAccelerationStructure";
    case ParamKind::Buffer: return "StructuredBuffer";
    default: return "unsupported";
    }
}

void printMesh(const std::string& name, const MeshData& mesh) {
    for (auto& line : describeMesh(name, mesh)) printf("%s\n", line.c_str());
}

// What `gpuspy new` writes. @NAME@ becomes the project's name.
const char* kStarterShader = R"slang(// @NAME@.slang: starter shader made by `gpuspy new`.
// Keep `gpuspy view @NAME@.json` open; it reloads when this file is saved.

// Per-frame values. The project file says where each one comes from.
struct Camera
{
    float4x4 viewProj;
    float3   position;
    float    time;
};
[[vk::binding(0, 0)]] ConstantBuffer<Camera> camera;

[[vk::binding(0, 1)]] Sampler2D albedoMap;

// Per-draw values.
struct DrawParams
{
    float4x4 model;
    float4   tint;
};
[[vk::push_constant]] DrawParams draw;

struct VertexInput
{
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldPosition;
    float3 worldNormal;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    float4 world = mul(draw.model, float4(input.position, 1.0));

    VertexOutput output;
    output.clipPosition  = mul(camera.viewProj, world);
    output.worldPosition = world.xyz;
    output.worldNormal   = mul((float3x3)draw.model, input.normal);
    output.uv            = input.uv;
    return output;
}

static const float3 kLightDir = normalize(float3(0.4, 1.0, 0.3));

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float4 albedo = albedoMap.Sample(input.uv) * draw.tint;
    float diffuse = max(dot(n, kLightDir), 0.0);

    // WATCH shows a value as a picture with its min, max and mean.
    WATCH(n);
    WATCH(diffuse);

    float3 color = albedo.rgb * (0.05 + diffuse);

    // CAPTURE_IF marks the frames where the condition is true for any pixel.
    CAPTURE_IF(any(isnan(color)));
    return float4(color, albedo.a);
}
)slang";

const char* kStarterProject = R"json(// @NAME@.json: starter project made by `gpuspy new`.
//   gpuspy view @NAME@.json       window with hot reload
//   gpuspy inspect @NAME@.json    lists the shader's inputs and watches
//   gpuspy run @NAME@.json        renders once and writes captures
{
  "shader": "@NAME@.slang",
  "size": [512, 512],
  // sphere, cube, plane, quad, fullscreen or a .obj, .gltf or .glb file. A
  // shape can be made to measure:
  //   { "shape": "plane", "size": [8, 8], "segments": 100, "uvScale": 4 }
  "mesh": "sphere",
  "clearColor": [0.02, 0.02, 0.03, 1],

  "camera": { "distance": 3.2, "yaw": 35, "pitch": 20, "fov": 45 },
  "model": { "spinY": 45 },

  // Shader input -> value. "@name" is a value gpuspy computes every frame.
  // Also possible: a formula ("=sin(time * 2)"), a colour ("#ff8800"), an
  // image file, or a gradient ({ "gradient": ["#000000", "#ffffff"] }).
  "inputs": {
    "camera.viewProj": "@viewProj",
    "camera.position": "@cameraPosition",
    "camera.time": "@time",
    "draw.model": "@model",
    "draw.tint": [1.0, 0.95, 0.9, 1.0],
    "albedoMap": "checker"
  }
}
)json";

// Creates <directory>/<name>.slang and <name>.json, named after the directory.
int newProject(const std::string& directory) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(directory);
    fs::path full = fs::weakly_canonical(fs::absolute(dir));
    if (!full.has_filename()) full = full.parent_path(); // "name/" ends in an empty part
    const std::string name = full.filename().string();
    if (name.empty()) throw std::runtime_error("cannot name a project after '" + directory + "'");

    const fs::path files[2] = {dir / (name + ".slang"), dir / (name + ".json")};
    for (auto& file : files)
        if (fs::exists(file)) throw std::runtime_error(file.string() + " already exists; nothing was written");
    std::error_code failed;
    fs::create_directories(dir, failed);
    if (failed) throw std::runtime_error("cannot create " + dir.string() + ": " + failed.message());

    const char* templates[2] = {kStarterShader, kStarterProject};
    for (int i = 0; i < 2; i++) {
        std::string text = templates[i];
        for (size_t at; (at = text.find("@NAME@")) != std::string::npos;) text.replace(at, 6, name);
        std::ofstream out(files[i], std::ios::binary);
        out << text;
        out.close();
        if (!out) throw std::runtime_error("cannot write " + files[i].string());
        printf("created %s\n", files[i].string().c_str());
    }
    const std::string project = files[1].string();
    const char* quote = project.find(' ') != std::string::npos ? "\"" : "";
    printf("next:   gpuspy view %s%s%s\n", quote, project.c_str(), quote);
    return 0;
}

// Lists what a shader needs from the project file and what it watches.
// `gridShown`: the line about a compute shader's grid is already printed.
void describe(const ShaderProgram& program, bool gridShown = false) {
    printf("\nvalues (set in the project file under \"inputs\"):\n");
    bool any = false;
    for (auto& p : program.params) {
        if (p.kind != ParamKind::UniformBuffer && p.kind != ParamKind::PushConstants) continue;
        if (p.kind == ParamKind::UniformBuffer)
            printf("  %s: %s, set %u binding %u, %u bytes\n", p.name.c_str(), kindLabel(p.kind), p.set,
                   p.binding, p.size);
        else
            printf("  %s: %s, %u bytes\n", p.name.c_str(), kindLabel(p.kind), p.size);
        for (auto& f : p.fields)
            printf("    %-28s %-10s offset %u\n", f.path.c_str(), f.typeName().c_str(), f.offset);
        any = true;
    }
    if (!any) printf("  (none)\n");

    printf("\ntextures, samplers and buffers:\n");
    any = false;
    for (auto& p : program.params) {
        if (p.kind == ParamKind::UniformBuffer || p.kind == ParamKind::PushConstants) continue;
        printf("  %-30s %-12s set %u binding %u%s\n", p.name.c_str(),
               p.kind == ParamKind::Unsupported ? ("unsupported: " + p.typeName).c_str() : kindLabel(p.kind),
               p.set, p.binding,
               p.kind == ParamKind::StorageImage ? "   (the pass's picture; takes no input)"
               : p.kind == ParamKind::Rays       ? "   (what rays can hit)"
                                                 : "");
        any = true;
        // What one element of a buffer is made of.
        if (p.kind == ParamKind::Buffer) {
            printf("    %s, %u bytes each\n", p.typeName.c_str(), p.stride);
            for (auto& f : p.elementFields)
                printf("    %-28s %-10s offset %u\n", f.path.empty() ? "(the element)" : f.path.c_str(),
                       f.typeName().c_str(), f.offset);
        }
    }
    if (!any) printf("  (none)\n");

    if (program.compute()) {
        if (!gridShown)
            printf("\ncompute shader: groups of %ux%ux%u threads, one thread for each cell of the pass's "
                   "\"size\"\n", program.threads[0], program.threads[1], program.threads[2]);
    } else if (program.traced()) {
        auto list = [&](Stage stage, bool numbered) {
            std::string names;
            const std::vector<std::string> all = program.rayShaderNames(stage);
            for (size_t i = 0; i < all.size(); i++)
                names += (i ? ", " : "") + all[i] + (numbered ? " (" + std::to_string(i) + ")" : "");
            return names.empty() ? std::string("(none)") : names;
        };
        printf("\nshaders that trace rays: the ray generation shader runs once for each cell of the pass's "
               "\"size\"\n");
        printf("  ray generation   %s\n", list(Stage::RayGeneration, false).c_str());
        printf("  miss             %s    the number is the one TraceRay takes\n", list(Stage::Miss, true).c_str());
        printf("  closest hit      %s    an object names its own with \"hit\"; the first is for the rest\n",
               list(Stage::ClosestHit, false).c_str());
        printf("  any hit          %s    for the objects that name one with \"anyHit\"\n",
               list(Stage::AnyHit, false).c_str());
    } else if (program.meshed()) {
        const bool task = !program.taskSpirv.empty();
        printf("\nmesh shader: hands on up to %u vertices and %u primitives each time it runs; the mesh is cut "
               "into meshlets of that size unless \"meshlets\" says otherwise\n"
               "  a draw %s for each meshlet, unless \"groups\" says how many groups to start\n",
               program.meshVertices, program.meshPrimitives,
               task ? ("starts one task shader thread, in groups of " + std::to_string(program.groupThreads) + ",").c_str()
                    : "runs the mesh shader once");
    } else {
        printf("\nvertex inputs:\n");
        for (auto& v : program.vertexInputs) {
            std::string stream = guessStream(v.name, v.semantic, v.semanticIndex);
            std::string type = v.components > 1 ? "float" + std::to_string(v.components) : "float";
            printf("  location %u  %-20s %-7s -> %s\n", v.location, v.name.c_str(), type.c_str(),
                   stream.empty() ? "(no automatic match, map it under \"vertex\")" : stream.c_str());
        }
        if (program.vertexInputs.empty()) printf("  (none)\n");
    }

    printf("\nwatches:\n");
    for (auto& w : program.watches)
        printf("  line %-5u %s%s   (%s shader%s)\n", w.line, w.trigger ? "capture if: " : "", w.name.c_str(),
               w.stage().c_str(), w.shape ? ", a shape" : "");
    if (program.watches.empty()) printf("  (none)\n");
}

int inspect(const std::string& path) {
    Compiler compiler;
    bool passList = false;
    if (endsWith(path, ".json")) {
        Project project = loadProject(path);
        passList = project.hasPassList;
        for (auto& pass : project.passes) {
            CompileOptions options;
            options.columnMajor = pass.columnMajor;
            ShaderProgram program = compiler.compile(pass.shader, options);
            if (!program.warnings.empty()) fprintf(stderr, "%s", program.warnings.c_str());
            if (passList) printf("%s==== pass %s ====\n", &pass == &project.passes[0] ? "" : "\n", pass.name.c_str());
            printf("shader  %s\n", pass.shader.c_str());
            if (program.compute())
                printf("%s\n", describeCompute(program, pass.render.width, pass.render.height).c_str());
            else if (!program.traced())
                printMesh(pass.mesh, loadPassMesh(pass));
            describe(program, true);
        }
    } else {
        ShaderProgram program = compiler.compile(path, {});
        if (!program.warnings.empty()) fprintf(stderr, "%s", program.warnings.c_str());
        printf("shader  %s\n", path.c_str());
        describe(program);
    }

    printf("\nbuilt-in values:");
    for (auto& n : builtinNames()) printf(" @%s", n.c_str());
    printf("\nbuilt-in textures: white black checker uv\n");
    printf("also:   a formula for a value (\"=sin(time * 2)\"), a colour for a value or a texture\n"
           "        (\"#ff8800\"), a gradient for a texture ({ \"gradient\": [\"#000000\", \"#ffffff\"] }),\n"
           "        \"repeat\" or \"clamp\" for a SamplerState\n"
           "        what rays can hit, for a RaytracingAccelerationStructure: \"@mesh\" (the pass's own),\n"
           "        \"<pass>.mesh\", { \"mesh\": ..., \"model\": { ... } } or a list of those\n");
    if (passList)
        printf("from other passes: <pass>.color and <pass>.depth as textures (passes listed above "
               "only), @<pass>.viewProj and the like as values\n");
    return 0;
}

struct RunOptions {
    std::string out = "gpuspy-out";
    uint32_t frames = 0; // 0: as the project says
};

void printStats(const Frame& frame, const std::vector<WatchStats>& stats) {
    // A watch in a function that two stages call is in "both".
    auto stageOf = [](const Watch& watch) {
        return (watch.stages & (watch.stages - 1)) ? std::string("both") : watch.stage();
    };
    int wide = 8; // "ray generation" is longer than the rest
    for (auto& watch : frame.watches) wide = std::max(wide, (int)stageOf(watch.watch).size());
    if (!frame.watches.empty())
        printf("  %-5s %-*s %-24s %-7s %8s  %-28s %-28s %-28s %s\n", "line", wide, "stage", "watch", "type", "pixels",
               "min", "max", "mean", "nan/inf");
    for (size_t w = 0; w < frame.watches.size(); w++) {
        auto& watch = frame.watches[w];
        auto& s = stats[w];
        std::string name = (watch.watch.trigger ? "if " : "") + watch.watch.name;
        if (name.size() > 24) name = name.substr(0, 21) + "...";
        std::string bad = std::to_string(s.nanCount) + "/" + std::to_string(s.infCount);
        const std::string stage = stageOf(watch.watch);
        printf("  %-5u %-*s %-24s %-7s %8u  %-28s %-28s %-28s %s\n", watch.watch.line, wide, stage.c_str(), name.c_str(),
               typeName(watch).c_str(), s.covered, joined(s.min, s.finite, watch.components).c_str(),
               joined(s.max, s.finite, watch.components).c_str(),
               joined(s.mean, s.finite, watch.components).c_str(), bad.c_str());
    }
}

// Runs the project once. `files` receives every file the result depends on,
// as far as the run got, so that a failed run can still be retried on change.
int run(Host& host, const std::string& projectPath, const RunOptions& options,
        std::vector<std::string>& files) {
    const std::string& outDir = options.out;
    const uint32_t errorsBefore = host.gpu ? host.gpu->validationErrors : 0;
    Reporter reporter;
    reporter.info = [](const std::string& line) { printf("%s\n", line.c_str()); };
    reporter.warning = [](const std::string& text) { fprintf(stderr, "%s", text.c_str()); };
    Session session(host, projectPath, options.frames, files, reporter);
    // Next to each capture, the mesh as it is at every position its vertex
    // shader watches.
    session.shapePictures = true;
    const Project& project = session.project;
    const bool passList = project.hasPassList;
    Gpu& gpu = host.device();
    // Every frame adds its statistics to the timeline, but only the frames
    // that are captured need every pixel. So in a run of several frames the
    // GPU works out the statistics and the pixels are fetched when wanted.
    const bool onDemand = project.frames > 1;
    if (onDemand) session.setReadback(Readback::Summary);

    // A project with a pass list keeps each pass in its own folder.
    auto passDir = [&](const std::string& base, const SessionPass& state) {
        return passList ? (std::filesystem::path(base) / state.pass->name).string() : base;
    };

    std::filesystem::create_directories(outDir);
    clearOutput(outDir);
    std::ofstream timeline;
    if (project.frames > 1 && session.anyWatch) {
        timeline.open((std::filesystem::path(outDir) / "timeline.csv").string());
        timeline << "frame,time,pass,line,watch,component,covered_pixels,min,max,mean,nan,inf,fired_pixels\n";
    }

    const uint32_t maxTriggerCaptures = 8;
    uint32_t triggerFrames = 0;
    for (uint32_t i = 0; i < project.frames; i++) {
        const FrameTime time = session.timeOf(i);
        const std::string firedBy = session.render(i);
        for (auto& state : session.passes)
            if (!state.shapeProblem.empty())
                throw std::runtime_error((project.hasPassList ? "pass \"" + state.pass->name + "\": " : "") +
                                         "\"shape\": " + state.shapeProblem);
        bool haveEveryPixel = !onDemand;
        auto fetchEveryPixel = [&] {
            if (!haveEveryPixel) session.readAll();
            haveEveryPixel = true;
        };

        for (auto& state : session.passes) {
            if (!timeline.is_open()) break;
            for (size_t w = 0; w < state.frame.watches.size(); w++) {
                auto& watch = state.frame.watches[w];
                auto& s = state.stats[w];
                std::string name = watch.watch.name;
                for (char& c : name)
                    if (c == ',' || c == '"') c = ' ';
                for (uint32_t c = 0; c < watch.components; c++) {
                    timeline << i << ',' << time.time << ',' << state.pass->name << ',' << watch.watch.line
                             << ',' << name << ',' << c << ',' << s.covered << ',';
                    if (s.finite[c]) timeline << s.min[c] << ',' << s.max[c] << ',' << s.mean[c];
                    else timeline << ",,"; // no finite values this frame
                    timeline << ',' << s.nanCount << ',' << s.infCount << ',' << s.fired << '\n';
                }
            }
        }

        // A trigger in any pass captures the whole frame, every pass of it.
        if (!firedBy.empty()) {
            triggerFrames++;
            if (triggerFrames <= maxTriggerCaptures) {
                char name[64];
                snprintf(name, sizeof name, "trigger_frame_%04u", i);
                std::string dir = (std::filesystem::path(outDir) / name).string();
                fetchEveryPixel();
                for (auto& state : session.passes) {
                    state.info.reason = firedBy;
                    writeCapture(passDir(dir, state), state.frame, state.stats, state.info);
                }
                printf("capture frame %u (t=%.3fs): %s -> %s\n", i, time.time, firedBy.c_str(), dir.c_str());
            }
        }

        if (i + 1 == project.frames) {
            printf("\nframe %u (t=%.3fs) -> %s\n", i, time.time, outDir.c_str());
            fetchEveryPixel();
            for (auto& state : session.passes) {
                state.info.reason = "last frame";
                writeCapture(passDir(outDir, state), state.frame, state.stats, state.info);
                if (passList) printf("pass %s -> %s\n", state.pass->name.c_str(), passDir(outDir, state).c_str());
                printStats(state.frame, state.stats);
            }
        }
    }

    if (triggerFrames > maxTriggerCaptures)
        printf("triggers fired on %u frames; only the first %u were captured\n", triggerFrames,
               maxTriggerCaptures);
    if (timeline.is_open()) printf("per-frame statistics -> %s/timeline.csv\n", outDir.c_str());
    if (gpu.validationErrors > errorsBefore) {
        fprintf(stderr, "%u Vulkan validation error(s)\n", gpu.validationErrors - errorsBefore);
        return 2;
    }
    return 0;
}

// Renders the project and compares what the preview window gets from the GPU
// (statistics, pictures, single pixels) with the same things computed on the
// CPU from a full readback. Returns 0 when they agree.
int check(Host& host, const std::string& projectPath, uint32_t frames) {
    std::vector<std::string> files;
    Reporter quiet;
    quiet.info = [](const std::string&) {};
    quiet.warning = [](const std::string& text) { fprintf(stderr, "%s", text.c_str()); };
    Session session(host, projectPath, frames, files, quiet);
    Gpu& gpu = host.device();
    Inspector& inspector = host.inspect();
    printf("device  %s%s\n", gpu.deviceName.c_str(), gpu.softwareDevice ? " (software renderer)" : "");

    // A statistic that differs, at most a few per watch.
    uint32_t problems = 0, compared = 0;
    auto differs = [&](const std::string& what, const char* field, double fromGpu, double fromCpu) {
        if (++problems <= 20)
            printf("  DIFFERS %s: %s is %.9g on the GPU, %.9g on the CPU\n", what.c_str(), field, fromGpu, fromCpu);
    };

    const uint32_t count = std::min(session.project.frames, 16u);
    for (uint32_t index = 0; index < count; index++) {
        // Spread over the whole run when it is longer than what is checked.
        const uint32_t frame = count > 1 ? (uint32_t)((uint64_t)index * (session.project.frames - 1) / (count - 1)) : 0;
        session.render(frame);
        // The statistics of every pass in one batch, as the window asks for them.
        std::vector<const Renderer*> renderers;
        for (auto& pass : session.passes) renderers.push_back(pass.renderer.get());
        gpu.submit([&](VkCommandBuffer cmd) { inspector.recordStats(cmd, renderers); });
        for (size_t p = 0; p < session.passes.size(); p++) {
            SessionPass& pass = session.passes[p];
            Renderer& renderer = *pass.renderer;
            const Frame& full = pass.frame;
            const size_t pixels = (size_t)full.width * full.height;
            const std::string where = "frame " + std::to_string(frame) + ", " + pass.pass->name;

            std::vector<WatchResult> kinds;
            std::vector<WatchStats> fromGpu = inspector.readStats(p, kinds);
            for (size_t i = 0; i < fromGpu.size(); i++) {
                const WatchStats& g = fromGpu[i];
                const WatchStats& c = pass.stats[i];
                const std::string what = where + ", " + full.watches[i].watch.name;
                compared++;
                if (kinds[i].kind != full.watches[i].kind) differs(what, "kind", (double)kinds[i].kind, (double)full.watches[i].kind);
                if (kinds[i].components != full.watches[i].components)
                    differs(what, "components", kinds[i].components, full.watches[i].components);
                if (g.covered != c.covered) differs(what, "covered", g.covered, c.covered);
                if (g.nanCount != c.nanCount) differs(what, "nan count", g.nanCount, c.nanCount);
                if (g.infCount != c.infCount) differs(what, "inf count", g.infCount, c.infCount);
                if (g.fired != c.fired) differs(what, "fired", g.fired, c.fired);
                for (uint32_t k = 0; k < full.watches[i].components; k++) {
                    if (g.finite[k] != c.finite[k]) differs(what, "finite", g.finite[k], c.finite[k]);
                    if (!c.finite[k]) continue;
                    if (g.min[k] != c.min[k]) differs(what, "min", g.min[k], c.min[k]);
                    if (g.max[k] != c.max[k]) differs(what, "max", g.max[k], c.max[k]);
                    // The GPU sums each row in single precision.
                    const double scale = std::max({std::fabs((double)c.min[k]), std::fabs((double)c.max[k]), 1e-30});
                    if (std::fabs(g.mean[k] - c.mean[k]) > 1e-5 * scale) differs(what, "mean", g.mean[k], c.mean[k]);
                }
            }

            // Pictures: the colour target and every watch, in the automatic range.
            Image picture = gpu.createImage(full.width, full.height, 1, VK_FORMAT_R8G8B8A8_UNORM,
                                            Inspector::pictureUsage() | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                            VK_IMAGE_ASPECT_COLOR_BIT, false);
            Buffer bytes = gpu.createBuffer(pixels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            std::vector<uint8_t> expected(pixels * 4);
            for (int layer = -1; layer < (int)full.watches.size(); layer++) {
                Inspector::Preview job;
                job.renderer = &renderer;
                job.layer = layer;
                job.picture = &picture;
                if (layer < 0) {
                    colorPixels(full, expected.data());
                } else {
                    previewRange(full.watches[layer], pass.stats[layer], job.range);
                    previewPixels(full.watches[layer], job.range, expected.data());
                }
                // Made and copied back in one submit, as the window makes and shows them.
                gpu.submit([&](VkCommandBuffer cmd) {
                    inspector.preview(cmd, {job});
                    transition(cmd, picture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    VkBufferImageCopy region{};
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    region.imageExtent = {full.width, full.height, 1};
                    vkCmdCopyImageToBuffer(cmd, picture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bytes.buffer,
                                           1, &region);
                });
                const uint8_t* got = (const uint8_t*)bytes.mapped;
                size_t off = 0, wrong = 0;
                for (size_t i = 0; i < pixels * 4; i++) {
                    const int d = std::abs((int)got[i] - (int)expected[i]);
                    off += d == 1;   // rounding at the last bit is allowed
                    wrong += d > 1;
                }
                compared++;
                const std::string name = layer < 0 ? "color" : full.watches[layer].watch.name;
                // A whole number often lands exactly between two bytes, where
                // either is right, and then does so over large areas.
                const bool ties = layer >= 0 && (full.watches[layer].kind == WatchKind::Int ||
                                                 full.watches[layer].kind == WatchKind::Uint);
                if (wrong) {
                    if (++problems <= 20)
                        printf("  DIFFERS %s, picture of %s: %zu of %zu bytes differ by more than 1\n",
                               where.c_str(), name.c_str(), wrong, pixels * 4);
                } else if (!ties && off > pixels * 4 / 50 && ++problems <= 20) {
                    printf("  DIFFERS %s, picture of %s: %zu of %zu bytes are off by 1\n", where.c_str(),
                           name.c_str(), off, pixels * 4);
                }
            }
            gpu.destroy(bytes);
            gpu.destroy(picture);

            // Single pixels, on a grid across the image.
            for (uint32_t gy = 0; gy < 5; gy++)
                for (uint32_t gx = 0; gx < 5; gx++) {
                    const uint32_t x = gx * (full.width - 1) / 4, y = gy * (full.height - 1) / 4;
                    const size_t i = (size_t)y * full.width + x;
                    PixelProbe probe = renderer.probe(x, y);
                    bool same = probe.floatColor ? memcmp(probe.colorFloat, &full.colorFloat[i * 4], 16) == 0
                                                 : memcmp(probe.color, &full.color[i * 4], 4) == 0;
                    for (size_t w = 0; w < full.watches.size(); w++) {
                        same = same && (probe.covered[w] != 0) == (full.watches[w].covered[i] != 0);
                        if (full.watches[w].covered[i])
                            same = same && memcmp(&probe.values[w * 4], &full.watches[w].values[i * 4], 16) == 0;
                    }
                    compared++;
                    if (!same && ++problems <= 20)
                        printf("  DIFFERS %s: pixel %u, %u read alone is not what the full readback has\n",
                               where.c_str(), x, y);
                }
        }
    }
    if (problems > 20) printf("  ... and %u more\n", problems - 20);
    printf("%u frame%s, %u comparisons: %s\n", count, count == 1 ? "" : "s", compared,
           problems ? "the GPU and the CPU disagree" : "the GPU and the CPU agree");

    // How long a frame takes the way the window renders it.
    session.setReadback(Readback::Summary);
    const uint32_t warmUp = 3, timed = 30;
    RenderTiming mean;
    for (uint32_t i = 0; i < warmUp + timed; i++) {
        session.render(i % session.project.frames);
        if (i >= warmUp) mean.blend(session.timing, 1.0 / (i - warmUp + 1));
    }
    printf("timing  as the window renders it, mean of %u frames\n", timed);
    for (auto& line : session.describeTiming(mean)) printf("%s\n", line.c_str());
    if (problems) return 1;
    return gpu.validationErrors ? 2 : 0;
}

volatile std::sig_atomic_t stopRequested = 0;

// Runs the project, then again every time one of its files changes.
int live(Host& host, const std::string& projectPath, const RunOptions& options) {
    // Keep messages in order when the output is piped or logged to a file.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::signal(SIGINT, [](int) { stopRequested = 1; });
    std::signal(SIGTERM, [](int) { stopRequested = 1; });

    auto canonical = [](const std::string& path) {
        std::error_code error;
        auto full = std::filesystem::weakly_canonical(path, error);
        return error ? path : full.string();
    };

    FileWatcher watcher;
    std::set<std::string> watched;
    bool haveOutput = false;
    while (!stopRequested) {
        std::vector<std::string> files;
        bool ok = false;
        auto started = std::chrono::steady_clock::now();
        try {
            run(host, projectPath, options, files);
            ok = true;
        } catch (const CompileError& e) {
            fprintf(stderr, "shader error:\n%s\n", e.what());
        } catch (const std::exception& e) {
            fprintf(stderr, "error: %s\n", e.what());
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - started).count();
        if (ok) haveOutput = true;
        else if (haveOutput)
            printf("\n%s still holds the last run that worked\n", options.out.c_str());

        // A failed run may not have got as far as listing every file (a shader
        // that does not compile has no list of includes), so keep the old ones.
        if (ok) watched.clear();
        for (auto& file : files) watched.insert(canonical(file));
        watcher.setFiles({watched.begin(), watched.end()});
        printf("%s in %lld ms; watching %zu file%s for changes, Ctrl+C to stop\n",
               ok ? "done" : "failed", (long long)ms, watcher.size(), watcher.size() == 1 ? "" : "s");
        fflush(stdout);

        std::vector<std::string> changed;
        while (!stopRequested && changed.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            changed = watcher.poll();
        }
        // Editors often write a file in several steps; wait until it is quiet.
        while (!stopRequested && !changed.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            std::vector<std::string> more = watcher.poll();
            if (more.empty()) break;
            for (auto& file : more)
                if (std::find(changed.begin(), changed.end(), file) == changed.end()) changed.push_back(file);
        }
        if (stopRequested) break;

        std::string names;
        for (auto& file : changed)
            names += (names.empty() ? "" : ", ") + std::filesystem::path(file).filename().string();
        char clock[16];
        std::time_t now = std::time(nullptr);
        std::strftime(clock, sizeof clock, "%H:%M:%S", std::localtime(&now));
        printf("\n---- %s  %s changed ----\n", clock, names.c_str());
    }
    printf("\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (!args.empty() && (args[0] == "--version" || args[0] == "version")) {
        printf("gpuspy %s, with Slang %s\n", version(), slangVersion().c_str());
        return 0;
    }
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        fputs(kUsage, args.empty() ? stderr : stdout);
        return args.empty() ? 1 : 0;
    }
    try {
        if (args[0] == "new" && args.size() == 2) return newProject(args[1]);
        if (args[0] == "inspect" && args.size() == 2) return inspect(args[1]);
        if ((args[0] == "run" || args[0] == "live" || args[0] == "view" || args[0] == "check") &&
            args.size() >= 2) {
            RunOptions options;
            std::string& out = options.out;
            uint32_t& frames = options.frames;
            Host host;
            GpuOptions& gpuOptions = host.gpuOptions;
            float viewScale = 0;
            for (size_t i = 2; i < args.size(); i++) {
                auto value = [&]() -> std::string {
                    if (i + 1 >= args.size()) throw std::runtime_error(args[i] + " needs a value");
                    return args[++i];
                };
                if (args[i] == "--out") out = value();
                else if (args[i] == "--frames" && args[0] != "view") {
                    std::string text = value();
                    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos ||
                        std::stoul(text) == 0)
                        throw std::runtime_error("--frames needs a positive whole number");
                    frames = (uint32_t)std::stoul(text);
                } else if (args[i] == "--scale" && args[0] == "view") {
                    std::string text = value();
                    char* end = nullptr;
                    viewScale = strtof(text.c_str(), &end);
                    if (text.empty() || *end || !(viewScale >= 0.25f && viewScale <= 8.0f))
                        throw std::runtime_error("--scale needs a number from 0.25 to 8");
                } else if (args[i] == "--device") gpuOptions.deviceFilter = value();
                else if (args[i] == "--validate") gpuOptions.validation = true;
                else throw std::runtime_error("unknown option '" + args[i] + "'");
            }
            if (args[0] == "view") {
#ifdef GPUSPY_HAS_VIEW
                ViewOptions viewOptions;
                viewOptions.project = args[1];
                viewOptions.out = out;
                viewOptions.scale = viewScale;
                return view(host, viewOptions);
#else
                (void)viewScale;
                throw std::runtime_error("this build has no preview window: GLFW was not found when it was "
                                         "configured. Install it or set GLFW_ROOT, then run cmake again. "
                                         "'gpuspy live' works without it.");
#endif
            }
            if (args[0] == "live") return live(host, args[1], options);
            if (args[0] == "check") return check(host, args[1], options.frames);
            std::vector<std::string> files;
            return run(host, args[1], options, files);
        }
        fputs(kUsage, stderr);
        return 1;
    } catch (const CompileError& e) {
        fprintf(stderr, "shader error:\n%s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
