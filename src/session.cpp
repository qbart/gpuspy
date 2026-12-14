#include "session.h"

#include <cstdarg>
#include <cstdio>
#include <set>

namespace gpuspy {

std::vector<std::string> describeMesh(const std::string& name, const MeshData& mesh) {
    char text[512];
    snprintf(text, sizeof text, "mesh    %s: %u vertices, %zu triangles; attributes: %s", name.c_str(),
             mesh.vertexCount, mesh.indices.size() / 3, mesh.streamNames().c_str());
    std::vector<std::string> lines{text};
    for (auto& note : mesh.notes) lines.push_back("note    mesh: " + note);
    return lines;
}

Session::Session(Host& host, const std::string& projectPath, uint32_t frames,
                 std::vector<std::string>& files, const Reporter& reporter, Readback readback) {
    auto say = [&](const char* format, ...) {
        char text[1024];
        va_list args;
        va_start(args, format);
        vsnprintf(text, sizeof text, format, args);
        va_end(args);
        if (reporter.info) reporter.info(text);
    };

    files.push_back(projectPath);
    project = loadProject(projectPath);
    if (frames) project.frames = frames;
    const bool passList = project.hasPassList;
    for (auto& pass : project.passes) {
        files.push_back(pass.shader);
        if (!pass.meshFile.empty()) files.push_back(pass.meshFile);
        for (auto& input : pass.inputs) {
            std::string from;
            bool depth;
            if (input.text.empty() || input.text[0] == '@') continue;
            if (parsePassOutput(input.text, from, depth)) continue;
            std::string image = textureFile(project, input.text);
            if (!image.empty()) files.push_back(image);
        }
    }

    // Compile every shader before anything else, so that all their source
    // files are known even if a later step fails.
    std::vector<ShaderProgram> programs;
    for (auto& pass : project.passes) {
        CompileOptions compileOptions;
        compileOptions.columnMajor = pass.columnMajor;
        programs.push_back(host.compiler.compile(pass.shader, compileOptions));
        if (!programs.back().warnings.empty() && reporter.warning)
            reporter.warning(programs.back().warnings);
        files.insert(files.end(), programs.back().dependencies.begin(), programs.back().dependencies.end());
    }

    Gpu& gpu = host.device();
    gpu_ = &gpu;
    const char* plural = project.frames == 1 ? "" : "s";
    say("device  %s%s", gpu.deviceName.c_str(), gpu.softwareDevice ? " (software renderer)" : "");
    if (passList) say("passes  %zu, %u frame%s", project.passes.size(), project.frames, plural);

    // Set up the passes in order and connect each one's inputs to what its
    // shader declares.
    passes.resize(project.passes.size());
    for (size_t index = 0; index < passes.size(); index++) {
        const Pass& pass = project.passes[index];
        SessionPass& state = passes[index];
        state.pass = &pass;
        const ShaderProgram& program = programs[index];
        try {
            if (passList) say(""), say("pass    %s", pass.name.c_str());
            say("shader  %s", pass.shader.c_str());
            if (passList) say("target  %ux%u", pass.render.width, pass.render.height);
            else say("target  %ux%u, %u frame%s", pass.render.width, pass.render.height, project.frames, plural);
            MeshData mesh = loadPassMesh(pass);
            for (auto& line : describeMesh(pass.mesh, mesh)) say("%s", line.c_str());
            state.renderer = std::make_unique<Renderer>(gpu, program, mesh, pass.render);
            Renderer& renderer = *state.renderer;

            std::set<std::string> bound;
            for (auto& input : pass.inputs) {
                const ShaderParam* param = program.findParam(input.path);
                bool isTexture = param && (param->kind == ParamKind::Texture ||
                                           param->kind == ParamKind::CombinedTexture);
                bool isField = false;
                for (auto& p : program.params)
                    for (auto& f : p.fields) isField = isField || f.path == input.path;

                if (isTexture) {
                    if (input.text.empty())
                        throw std::runtime_error("input \"" + input.path + "\" is a texture; give it a "
                                                 "texture name (white, black, checker, uv), an image file"
                                                 " or the output of an earlier pass (<pass>.color)");
                    std::string from;
                    bool depth = false;
                    if (parsePassOutput(input.text, from, depth) && project.findPass(from)) {
                        size_t source = (size_t)(project.findPass(from) - project.passes.data());
                        if (source >= index)
                            throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                     "\" is not rendered yet at this point; a pass can "
                                                     "only read passes listed above it");
                        const Renderer& earlier = *passes[source].renderer;
                        renderer.setTexture(input.path, depth ? earlier.depthTarget() : earlier.colorTarget());
                    } else if (!from.empty()) {
                        throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                 "\" names the pass \"" + from + "\", which does not exist");
                    } else {
                        renderer.setTexture(input.path, loadTexture(project, input.text, input.srgb));
                    }
                    state.textureNames[input.path] = input.text;
                } else if (isField) {
                    UniformSource source{input.path, {}, &pass, input.numbers};
                    if (!input.text.empty()) {
                        if (input.text[0] != '@')
                            throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                     "\" is not a value; built-in values start with @");
                        // "@viewProj" is this pass's own, "@shadow.viewProj" that of the pass "shadow".
                        source.builtin = input.text.substr(1);
                        size_t dot = source.builtin.find('.');
                        if (dot != std::string::npos) {
                            std::string other = source.builtin.substr(0, dot);
                            source.from = project.findPass(other);
                            if (!source.from)
                                throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                         "\" names the pass \"" + other + "\", which does not exist");
                            source.builtin = source.builtin.substr(dot + 1);
                        }
                        builtinValue(*source.from, {}, source.builtin); // fails now if the name is unknown
                    }
                    state.sources.push_back(std::move(source));
                } else {
                    throw std::runtime_error("input \"" + input.path + "\" does not exist in the shader; run "
                                             "'gpuspy inspect " + projectPath + "' to list its inputs");
                }
                bound.insert(input.path);
            }
            for (auto& p : program.params) {
                for (auto& f : p.fields)
                    if (!bound.count(f.path))
                        say("note    %s (%s) has no input and stays zero", f.path.c_str(), f.typeName().c_str());
                if ((p.kind == ParamKind::Texture || p.kind == ParamKind::CombinedTexture) && !bound.count(p.name))
                    say("note    texture %s has no input and is white", p.name.c_str());
            }
            if (!renderer.watchesVisibleFragmentOnly())
                say("note    the shader writes depth, so each watch shows the last fragment drawn at a "
                       "pixel, not necessarily the visible one");
        } catch (const std::exception& e) {
            if (!passList) throw;
            throw std::runtime_error("pass \"" + pass.name + "\": " + e.what());
        }
    }

    for (auto& program : programs) anyWatch = anyWatch || !program.watches.empty();
    readback_ = readback;
    if (readback_ == Readback::Summary) inspector_ = &host.inspect();
}

FrameTime Session::timeOf(uint32_t frame) const {
    return {frame, (float)frame / project.fps, 1.0f / project.fps};
}

std::string Session::render(uint32_t frame, const std::function<void(VkCommandBuffer)>& more) {
    const FrameTime time = timeOf(frame);
    std::vector<const Renderer*> renderers;
    for (auto& state : passes) {
        state.info = {};
        state.info.frame = frame;
        state.info.time = time.time;
        state.info.device = gpu_->deviceName;
        state.info.pass = state.pass->name;
        state.info.shader = state.pass->shader;
        state.info.textures = state.textureNames;
        for (auto& source : state.sources) {
            std::vector<double> values = source.builtin.empty()
                                             ? source.numbers
                                             : builtinValue(*source.from, time, source.builtin);
            state.renderer->setUniform(source.path, values);
            state.info.uniforms[source.path] = values;
        }
        renderers.push_back(state.renderer.get());
    }

    // The whole frame in one submit: every pass, then what is wanted of them.
    gpu_->submit([&](VkCommandBuffer cmd) {
        for (auto& state : passes) state.renderer->draw(cmd);
        if (readback_ == Readback::Full)
            for (auto& state : passes) state.renderer->copyFrame(cmd);
        else
            inspector_->recordStats(cmd, renderers);
        if (more) more(cmd);
    });

    std::string firedBy;
    for (size_t p = 0; p < passes.size(); p++) {
        SessionPass& state = passes[p];
        state.stats.clear();
        if (readback_ == Readback::Full) {
            state.frame = state.renderer->frame();
            for (auto& watch : state.frame.watches) state.stats.push_back(computeStats(watch));
        } else {
            state.frame = {};
            state.frame.width = state.pass->render.width;
            state.frame.height = state.pass->render.height;
            state.stats = inspector_->readStats(p, state.frame.watches);
        }
        for (size_t i = 0; i < state.frame.watches.size(); i++) {
            const Watch& watch = state.frame.watches[i].watch;
            if (watch.trigger && state.stats[i].fired && firedBy.empty())
                firedBy = (project.hasPassList ? state.pass->name + ": " : "") + "CAPTURE_IF(" + watch.name + ")";
        }
    }
    return firedBy;
}

void Session::readAll() {
    gpu_->submit([&](VkCommandBuffer cmd) {
        for (auto& state : passes) state.renderer->copyFrame(cmd);
    });
    for (auto& state : passes) {
        state.frame = state.renderer->frame();
        state.stats.clear();
        for (auto& watch : state.frame.watches) state.stats.push_back(computeStats(watch));
    }
}

} // namespace gpuspy
