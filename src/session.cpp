#include "session.h"

#include <algorithm>
#include <chrono>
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

std::string describeMeshShader(const ShaderProgram& program, uint32_t meshlets, uint32_t maxVertices,
                               uint32_t maxTriangles, uint32_t groups) {
    char text[320];
    const bool task = !program.taskSpirv.empty();
    if (task)
        snprintf(text, sizeof text,
                 "meshlets %u of up to %u vertices and %u triangles; %u group%s of %u task shader thread%s, which "
                 "start the mesh shader",
                 meshlets, maxVertices, maxTriangles, groups, groups == 1 ? "" : "s", program.groupThreads,
                 program.groupThreads == 1 ? "" : "s");
    else
        snprintf(text, sizeof text, "meshlets %u of up to %u vertices and %u triangles; the mesh shader runs %u time%s",
                 meshlets, maxVertices, maxTriangles, groups, groups == 1 ? "" : "s");
    return text;
}

std::string describeRays(const ShaderProgram& program, uint32_t width, uint32_t height, uint32_t depth) {
    auto list = [&](Stage stage) {
        std::string names;
        for (auto& name : program.rayShaderNames(stage)) names += (names.empty() ? "" : ", ") + name;
        return names.empty() ? std::string("none") : names;
    };
    std::string text = "traced  " + std::to_string(width) + "x" + std::to_string(height) + " rays from " +
                       list(Stage::RayGeneration) + ", up to " + std::to_string(depth) + " deep; miss: " +
                       list(Stage::Miss) + "; closest hit: " + list(Stage::ClosestHit);
    if (!program.rayShaderNames(Stage::AnyHit).empty()) text += "; any hit: " + list(Stage::AnyHit);
    return text;
}

std::string describeCompute(const ShaderProgram& program, uint32_t width, uint32_t height) {
    const uint32_t* t = program.threads;
    const uint32_t groupsX = (width + t[0] - 1) / t[0], groupsY = (height + t[1] - 1) / t[1];
    char text[512];
    int length = snprintf(text, sizeof text, "compute %ux%u cells in %ux%u groups of %ux%ux%u threads", width,
                          height, groupsX, groupsY, t[0], t[1], t[2]);
    const uint32_t ranX = groupsX * t[0], ranY = groupsY * t[1];
    if (ranX != width || ranY != height || t[2] != 1)
        snprintf(text + length, sizeof text - (size_t)length,
                 "; the threads cover %ux%ux%u, and only those inside the grid%s keep watches", ranX, ranY, t[2],
                 t[2] != 1 ? " with z = 0" : "");
    return text;
}

Session::Session(Host& host, const std::string& projectPath, uint32_t frames,
                 std::vector<std::string>& files, const Reporter& reporter, Readback readback,
                 const std::function<void(Project&)>& adjust) {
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
    if (adjust) adjust(project);
    if (frames) project.frames = frames;
    const bool passList = project.hasPassList;
    for (auto& pass : project.passes) {
        files.push_back(pass.shader);
        if (!pass.meshFile.empty()) files.push_back(pass.meshFile);
        for (auto& input : pass.inputs) {
            std::string from;
            bool depth;
            for (auto& object : input.objects)
                if (!object.own.meshFile.empty()) files.push_back(object.own.meshFile);
            if (input.text.empty() || input.text[0] == '@') continue;
            if (parsePassOutput(input.text, from, depth)) continue;
            // A name that is no texture after all is reported further down; a
            // file of that name is unlikely to exist, and watching for it is harmless.
            std::string image = textureFile(project, input);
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
    host_ = &host;
    gpu_ = &gpu;
    const char* plural = project.frames == 1 ? "" : "s";
    say("device  %s%s", gpu.deviceName.c_str(), gpu.softwareDevice ? " (software renderer)" : "");
    if (passList) say("passes  %zu, %u frame%s", project.passes.size(), project.frames, plural);

    // The mesh of a pass and its meshlets, loaded once however many buffers
    // ask for them.
    std::map<const Pass*, MeshData> meshes;
    std::map<const Pass*, Meshlets> meshlets;
    auto meshOf = [&](const Pass& pass) -> const MeshData& {
        auto found = meshes.find(&pass);
        if (found == meshes.end()) found = meshes.emplace(&pass, loadPassMesh(pass)).first;
        return found->second;
    };
    // How large the meshlets of a pass's mesh are: as the project says, else
    // as large as the pass's mesh shader can hand on in one go.
    auto meshletSizes = [&](const Pass& pass, uint32_t& vertices, uint32_t& triangles) {
        const ShaderProgram& program = programs[(size_t)(&pass - project.passes.data())];
        vertices = pass.meshletVertices ? pass.meshletVertices : program.meshed() ? std::min(program.meshVertices, 256u) : 64;
        triangles = pass.meshletTriangles ? pass.meshletTriangles : program.meshed() ? program.meshPrimitives : 124;
        if (program.meshed() && (vertices > program.meshVertices || triangles > program.meshPrimitives))
            throw std::runtime_error("\"meshlets\" asks for up to " + std::to_string(vertices) + " vertices and " +
                                     std::to_string(triangles) + " triangles in each, and the mesh shader hands on at "
                                     "most " + std::to_string(program.meshVertices) + " and " +
                                     std::to_string(program.meshPrimitives) + " at a time");
    };
    auto meshletsOf = [&](const Pass& pass) -> const Meshlets& {
        auto found = meshlets.find(&pass);
        if (found == meshlets.end()) {
            uint32_t vertices, triangles;
            meshletSizes(pass, vertices, triangles);
            found = meshlets.emplace(&pass, buildMeshlets(meshOf(pass), vertices, triangles)).first;
        }
        return found->second;
    };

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
            MeshData mesh;
            if (!program.grid()) {
                mesh = meshOf(pass);
                for (auto& line : describeMesh(pass.mesh, mesh)) say("%s", line.c_str());
            }
            state.renderer = std::make_unique<Renderer>(gpu, program, mesh, pass.render);
            Renderer& renderer = *state.renderer;
            if (program.meshed()) {
                // One thread for each meshlet unless the pass says otherwise.
                const uint32_t count = meshletsOf(pass).count();
                const uint32_t groups = pass.meshGroups ? pass.meshGroups
                                                        : (count + program.groupThreads - 1) / program.groupThreads;
                renderer.setMeshGroups(groups);
                uint32_t vertices, triangles;
                meshletSizes(pass, vertices, triangles);
                say("%s", describeMeshShader(program, count, vertices, triangles, groups).c_str());
            }
            if (program.compute()) say("%s", describeCompute(program, pass.render.width, pass.render.height).c_str());
            if (program.traced())
                say("%s", describeRays(program, pass.render.width, pass.render.height, renderer.rayDepth()).c_str());

            // What the rays of a RaytracingAccelerationStructure can hit: the
            // meshes listed, each where its model puts it.
            auto placeRays = [&](const std::string& path, const std::vector<const RayObject*>& objects) {
                SessionRays rays;
                rays.path = path;
                std::vector<MeshData> meshes;
                for (const RayObject* object : objects) {
                    const Placed* placed = &object->own;
                    if (!object->from.empty()) {
                        std::string other;
                        parsePassMesh(object->from, other);
                        const Pass* source = other.empty() ? &pass : project.findPass(other);
                        if (!source)
                            throw std::runtime_error("input \"" + path + "\": \"" + object->from +
                                                     "\" names the pass \"" + other + "\", which does not exist");
                        const ShaderProgram& theirs = programs[(size_t)(source - project.passes.data())];
                        if (theirs.grid())
                            throw std::runtime_error("input \"" + path + "\": \"" + object->from + "\" asks for the "
                                                     "mesh of " + (other.empty() ? "this pass" : "the pass \"" + other + "\"") +
                                                     ", which " + (theirs.traced() ? "traces rays" : "runs a compute shader") +
                                                     " and has none; give a mesh of its own: { \"mesh\": \"sphere\" }");
                        placed = source;
                    }
                    meshes.push_back(loadPassMesh(*placed));
                    rays.objects.push_back(placed);
                }
                std::vector<const MeshData*> pointers;
                for (auto& mesh : meshes) pointers.push_back(&mesh);
                rays.scene = std::make_unique<RayScene>(gpu, pointers);
                rays.meshes = std::move(meshes);
                // Which hit shaders run for each, where shaders of their own
                // trace the rays.
                std::vector<RayHit> hits;
                std::string names;
                for (size_t i = 0; i < objects.size(); i++) {
                    const RayObject& object = *objects[i];
                    std::string name = object.describe();
                    if (program.traced()) {
                        RayHit hit;
                        try {
                            hit.group = program.hitGroup(object.hit, object.anyHit);
                        } catch (const std::runtime_error& e) {
                            throw std::runtime_error("input \"" + path + "\": object " + std::to_string(i) + ": " + e.what());
                        }
                        hit.opaque = object.anyHit.empty();
                        hits.push_back(hit);
                        const std::vector<std::string> closest = program.rayShaderNames(Stage::ClosestHit);
                        const std::string runs = !object.hit.empty() ? object.hit : closest.empty() ? "" : closest[0];
                        if (!runs.empty() || !object.anyHit.empty())
                            name += " (" + runs + (runs.empty() || object.anyHit.empty() ? "" : ", ") + object.anyHit + ")";
                    } else if (!object.hit.empty() || !object.anyHit.empty()) {
                        throw std::runtime_error("input \"" + path + "\": object " + std::to_string(i) + ": \"" +
                                                 (object.hit.empty() ? "anyHit" : "hit") + "\" names a shader for "
                                                 "rays that hit the mesh, and this pass has none: its rays are "
                                                 "traced inside a shader, which sees to every hit itself");
                    }
                    names += (names.empty() ? "" : ", ") + name;
                }
                if (!hits.empty()) rays.scene->setHits(hits);
                renderer.setRays(path, rays.scene->structure());
                say("rays    %s can hit %s: %llu triangles in %zu mesh%s", path.c_str(), names.c_str(),
                    (unsigned long long)rays.scene->triangles(), objects.size(), objects.size() == 1 ? "" : "es");
                state.textureNames[path] = names;
                state.rays.push_back(std::move(rays));
            };

            // What a StructuredBuffer holds: numbers written out in the
            // project file, or part of a mesh.
            auto fillBuffer = [&](const ShaderParam& buffer, const InputBinding& input) {
                const std::string quoted = "input \"" + input.path + "\"";
                BufferContents contents;
                std::string holds;
                if (input.text.empty()) {
                    if (input.numbers.empty() || !input.formulas.empty() || input.isColour || !input.gradient.empty() ||
                        !input.objects.empty())
                        throw std::runtime_error(quoted + " is a buffer; give it a list of numbers or part of a "
                                                 "mesh (\"@mesh.vertices\", \"@mesh.indices\", \"@mesh.meshlets\", ...)");
                    const uint32_t each = buffer.elementComponents();
                    if (each == 0 || input.numbers.size() % each)
                        throw std::runtime_error(quoted + " takes " + std::to_string(each) + " number" +
                                                 (each == 1 ? "" : "s") + " for each element, and " +
                                                 std::to_string(input.numbers.size()) + " were given");
                    contents = packRows(buffer, input.numbers, each, "the list");
                    holds = "the numbers given";
                } else {
                    // "<what>.<part>": the mesh of a pass, or the meshes rays can hit.
                    const size_t dot = input.text.rfind('.');
                    const std::string what = dot == std::string::npos ? "" : input.text.substr(0, dot);
                    const std::string part = dot == std::string::npos ? "" : input.text.substr(dot + 1);
                    std::string other;
                    const SessionRays* rays = nullptr;
                    for (auto& candidate : state.rays)
                        if (candidate.path == what) rays = &candidate;
                    auto numbers = [](const std::vector<uint32_t>& from) {
                        return std::vector<double>(from.begin(), from.end());
                    };
                    // Indices come one by one, or three to an element that
                    // takes a whole triangle.
                    const uint32_t corners = buffer.elementComponents() == 3 ? 3 : 1;
                    if (rays) {
                        std::vector<const MeshData*> meshes;
                        for (auto& mesh : rays->meshes) meshes.push_back(&mesh);
                        if (part == "vertices") {
                            contents = packVertices(buffer, meshes, pass.render.vertexMap);
                        } else if (part == "indices") {
                            // Of all the meshes, each counting from where its
                            // own vertices start in "<what>.vertices".
                            std::vector<double> all;
                            uint32_t firstVertex = 0;
                            for (const MeshData* mesh : meshes) {
                                for (uint32_t index : mesh->indices) all.push_back(index + firstVertex);
                                firstVertex += mesh->vertexCount;
                            }
                            contents = packRows(buffer, all, corners, "an index");
                        } else if (part == "objects") {
                            std::vector<double> rows;
                            uint32_t firstIndex = 0, firstVertex = 0;
                            for (const MeshData* mesh : meshes) {
                                for (uint32_t number : {firstIndex, (uint32_t)mesh->indices.size(), firstVertex, mesh->vertexCount})
                                    rows.push_back(number);
                                firstIndex += (uint32_t)mesh->indices.size();
                                firstVertex += mesh->vertexCount;
                            }
                            contents = packRows(buffer, rows, 4, "an object");
                        } else {
                            throw std::runtime_error(quoted + ": \"" + input.text + "\" is no part of what the rays of \"" +
                                                     what + "\" can hit; there are \"" + what + ".vertices\", \"" + what +
                                                     ".indices\" and \"" + what + ".objects\"");
                        }
                        holds = part + " of what " + what + " can hit";
                    } else if (parsePassMesh(what, other)) {
                        const Pass* source = other.empty() ? &pass : project.findPass(other);
                        if (!source)
                            throw std::runtime_error(quoted + ": \"" + input.text + "\" names the pass \"" + other +
                                                     "\", which does not exist");
                        const ShaderProgram& theirs = programs[(size_t)(source - project.passes.data())];
                        if (theirs.grid())
                            throw std::runtime_error(quoted + ": \"" + input.text + "\" asks for the mesh of " +
                                                     (other.empty() ? "this pass" : "the pass \"" + other + "\"") +
                                                     ", which " + (theirs.traced() ? "traces rays" : "runs a compute shader") +
                                                     " and has none");
                        const MeshData& mesh = meshOf(*source);
                        if (part == "vertices") contents = packVertices(buffer, {&mesh}, pass.render.vertexMap);
                        else if (part == "indices") contents = packRows(buffer, numbers(mesh.indices), corners, "an index");
                        else if (part == "meshlets") contents = packRows(buffer, meshletsOf(*source).ranges, 8, "a meshlet", 4);
                        else if (part == "meshletVertices")
                            contents = packRows(buffer, numbers(meshletsOf(*source).vertices), 1, "a meshlet's vertex");
                        else if (part == "meshletTriangles")
                            contents = packRows(buffer, numbers(meshletsOf(*source).triangles), 1, "a meshlet's triangle");
                        else
                            throw std::runtime_error(quoted + ": \"" + input.text + "\" is no part of a mesh; there are "
                                                     "\"@mesh.vertices\", \"@mesh.indices\", \"@mesh.meshlets\", "
                                                     "\"@mesh.meshletVertices\" and \"@mesh.meshletTriangles\"");
                        holds = part + " of " + (other.empty() ? "the mesh" : "the mesh of " + other);
                    } else {
                        throw std::runtime_error(quoted + " is a buffer; give it a list of numbers, part of a mesh "
                                                 "(\"@mesh.vertices\", \"@mesh.indices\", \"@mesh.meshlets\", "
                                                 "\"@mesh.meshletVertices\", \"@mesh.meshletTriangles\", or the same "
                                                 "after \"<pass>.mesh\") or of what rays can hit (\"<its input>.vertices\", "
                                                 "\".indices\", \".objects\")");
                    }
                }
                renderer.setBuffer(input.path, contents.bytes.data(), contents.bytes.size());
                say("buffer  %s holds %s: %u element%s of %u bytes", input.path.c_str(), holds.c_str(), contents.count,
                    contents.count == 1 ? "" : "s", buffer.stride);
                state.textureNames[input.path] = input.text.empty() ? std::to_string(contents.count) + " elements" : input.text;
            };
            std::vector<std::pair<const ShaderParam*, const InputBinding*>> buffers; // filled once the rays are placed

            std::set<std::string> bound;
            for (auto& input : pass.inputs) {
                const ShaderParam* param = program.findParam(input.path);
                bool isTexture = param && (param->kind == ParamKind::Texture ||
                                           param->kind == ParamKind::CombinedTexture);
                const UniformField* field = nullptr;
                for (auto& p : program.params)
                    for (auto& f : p.fields)
                        if (f.path == input.path) field = &f;
                const bool isField = field != nullptr;
                const std::string quoted = "input \"" + input.path + "\"";

                const bool isRays = param && param->kind == ParamKind::Rays;
                if (!input.objects.empty() && !isRays && (param || isField) &&
                    !(param && param->kind == ParamKind::Buffer))
                    throw std::runtime_error(quoted + " is a " + (isField ? field->typeName() : param->typeName) +
                                             "; meshes can only be given to a RaytracingAccelerationStructure");

                if (isRays) {
                    std::vector<const RayObject*> objects;
                    for (auto& object : input.objects) objects.push_back(&object);
                    RayObject named;
                    std::string other;
                    if (objects.empty()) {
                        if (!parsePassMesh(input.text, other))
                            throw std::runtime_error(quoted + " is what rays can hit; give it \"@mesh\" (the mesh "
                                                     "of the pass itself), \"<pass>.mesh\", { \"mesh\": ... } "
                                                     "for a mesh of its own, or a list of those");
                        named.from = input.text;
                        objects.push_back(&named);
                    }
                    placeRays(input.path, objects);
                } else if (param && param->kind == ParamKind::Buffer) {
                    buffers.push_back({param, &input});
                } else if (isTexture) {
                    if (!input.isTexture())
                        throw std::runtime_error(quoted + " is a texture; give it a texture name (white, black, "
                                                 "checker, uv), an image file, a colour (\"#rrggbb\"), a "
                                                 "gradient or the output of an earlier pass (<pass>.color)");
                    if (input.wrapGiven && param->kind == ParamKind::Texture)
                        throw std::runtime_error(quoted + " is a Texture2D, which wraps the way the SamplerState "
                                                 "it is sampled with does; give that sampler \"repeat\" or "
                                                 "\"clamp\" instead of \"wrap\" here");
                    std::string from;
                    bool depth = false;
                    if (parsePassOutput(input.text, from, depth) && project.findPass(from)) {
                        size_t source = (size_t)(project.findPass(from) - project.passes.data());
                        if (source >= index)
                            throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                     "\" is not rendered yet at this point; a pass can "
                                                     "only read passes listed above it");
                        const Renderer& earlier = *passes[source].renderer;
                        if (depth && earlier.grid())
                            throw std::runtime_error(quoted + ": the pass \"" + from + "\" " +
                                                     (earlier.compute() ? "runs a compute shader" : "traces rays") +
                                                     ", which leaves no depth; its picture is \"" + from + ".color\"");
                        renderer.setTexture(input.path, depth ? earlier.depthTarget() : earlier.colorTarget(),
                                            input.wrap);
                    } else if (!from.empty()) {
                        throw std::runtime_error("input \"" + input.path + "\": \"" + input.text +
                                                 "\" names the pass \"" + from + "\", which does not exist");
                    } else {
                        renderer.setTexture(input.path, loadTexture(project, input), input.wrap);
                    }
                    state.textureNames[input.path] = input.describe();
                } else if (param && param->kind == ParamKind::StorageImage) {
                    throw std::runtime_error(quoted + " is the image the shader writes to, which is "
                                             "the pass's own picture; it takes no input");
                } else if (param && param->kind == ParamKind::Sampler) {
                    if (input.text != "repeat" && input.text != "clamp")
                        throw std::runtime_error(quoted + " is a SamplerState; give it \"repeat\" or \"clamp\"");
                    renderer.setSampler(input.path, input.text == "clamp" ? Wrap::Clamp : Wrap::Repeat);
                    state.textureNames[input.path] = input.text;
                } else if (isField) {
                    UniformSource source{input.path, {}, &pass, input.numbers, input.formulas, input.isColour};
                    if (!input.gradient.empty())
                        throw std::runtime_error(quoted + " is a " + field->typeName() +
                                                 "; a gradient can only be given to a texture");
                    if (input.isColour) {
                        // Red, green and blue, with the alpha for a float4.
                        const bool vector = field->scalar == ScalarKind::Float && field->rows == 1 && field->count == 1;
                        if (!vector || (field->cols != 3 && field->cols != 4))
                            throw std::runtime_error(quoted + " is a " + field->typeName() + "; a colour (\"" +
                                                     input.colour.text() + "\") needs a float3 or a float4");
                        if (field->cols == 3 && input.colour.hasAlpha)
                            throw std::runtime_error(quoted + " is a float3 and has no place for the alpha of \"" +
                                                     input.colour.text() + "\"");
                        source.numbers = input.colour.linear();
                        source.numbers.resize(field->cols);
                    }
                    if (!input.text.empty()) {
                        if (input.text[0] != '@')
                            throw std::runtime_error(quoted + ": \"" + input.text + "\" is not a value; built-in "
                                                     "values start with @, formulas with = and colours with #");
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
                        if (source.builtin == "meshletCount") {
                            // Does not change, and takes the whole mesh to work out.
                            source.numbers = {(double)meshletsOf(*source.from).count()};
                            source.builtin.clear();
                        } else {
                            builtinValue(*source.from, {}, source.builtin); // fails now if the name is unknown
                        }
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
                if (p.kind == ParamKind::Rays && !bound.count(p.name)) {
                    if (program.grid())
                        throw std::runtime_error("\"" + p.name + "\" has no input, and a pass that " +
                                                 (program.traced() ? "traces rays" : "runs a compute shader") +
                                                 " has no mesh of its own for them to hit; list some under "
                                                 "\"inputs\": \"" + p.name + "\": [{ \"mesh\": \"sphere\" }]");
                    RayObject own;
                    own.from = "@mesh";
                    placeRays(p.name, {&own});
                    say("note    %s has no input, so its rays can hit the pass's own mesh", p.name.c_str());
                }
                if (p.kind == ParamKind::Buffer && !bound.count(p.name))
                    say("note    buffer %s has no input and holds one element of zeros", p.name.c_str());
            }
            for (auto& [buffer, input] : buffers) fillBuffer(*buffer, *input);
            if (program.grid()) {
                bool writes = false;
                for (auto& p : program.params) writes = writes || p.kind == ParamKind::StorageImage;
                if (!writes)
                    say("note    the %s shader has no RWTexture2D to write to, so the pass's picture "
                        "stays the clear colour", program.traced() ? "ray generation" : "compute");
            }
            // What WATCH_SHAPE marks gets a picture of the mesh drawn there,
            // where gpuspy can make one.
            for (size_t w = 0; w < program.watches.size(); w++) {
                const Watch& watch = program.watches[w];
                if (!watch.shape) continue;
                if (program.shapeSlot(w) >= 0) {
                    state.shapeViews.push_back(w);
                    continue;
                }
                std::string why;
                if (program.grid() || !watch.carried)
                    why = "it is in the " + watch.stage() + " shader, and a shape is a position watched in the last "
                          "shader before the fragment shader" +
                          (program.grid() ? std::string() : " (here the " + std::string(stageName(program.carrier)) + " shader)");
                else if (program.carrier == Stage::Mesh && !watch.perVertex)
                    why = "a mesh shader has to say which of its vertices a position is of: WATCH_SHAPE_AT(vertex, x)";
                else
                    why = "gpuspy did not find where the " + std::string(stageName(program.carrier)) +
                          " shader hands over its SV_Position";
                say("note    WATCH_SHAPE '%s' is watched like any value, but cannot be shown as a shape: %s",
                    watch.name.c_str(), why.c_str());
            }
            if (!pass.shapeWatch.empty()) {
                setShape(index, pass.shapeWatch);
                say("shape   the mesh is drawn where the watch '%s' puts it", pass.shapeWatch.c_str());
            }
            size_t carried = 0;
            for (auto& watch : program.watches) carried += watch.carried;
            if (carried && program.carrier == Stage::Mesh)
                say("note    %zu of the watches %s in the mesh shader; %s shown on the triangles each run of it "
                    "made, as it was when the run ended",
                    carried, carried == 1 ? "is" : "are", carried == 1 ? "it is" : "each is");
            else if (carried)
                say("note    %zu of the watches %s in the %s shader; %s shown where its triangles are "
                    "visible, floats blended across each triangle, other values as its first vertex had them",
                    carried, carried == 1 ? "is" : "are", stageName(program.carrier),
                    carried == 1 ? "it is" : "each is");
            if (!renderer.watchesVisibleFragmentOnly())
                say("note    the shader writes depth, so each watch shows the last fragment drawn at a "
                       "pixel, not necessarily the visible one");
        } catch (const std::exception& e) {
            if (!passList) throw;
            throw std::runtime_error("pass \"" + pass.name + "\": " + e.what());
        }
    }

    for (auto& program : programs) anyWatch = anyWatch || !program.watches.empty();
    setReadback(readback);
    timer_ = std::make_unique<GpuTimer>(gpu, (uint32_t)passes.size() + 2);
}

void Session::setReadback(Readback readback) {
    readback_ = readback;
    if (readback_ == Readback::Summary) inspector_ = &host_->inspect();
}

std::vector<double> UniformSource::values(const FrameTime& time, const Pass& pass) const {
    if (!builtin.empty()) return builtinValue(*from, time, builtin);
    std::vector<double> out = numbers;
    if (formulas.empty()) return out;
    const FormulaVariables variables{time.time, time.deltaTime, (double)time.frame, (double)pass.render.width,
                                     (double)pass.render.height};
    for (size_t i = 0; i < out.size() && i < formulas.size(); i++)
        if (!formulas[i].empty()) out[i] = formulas[i].evaluate(variables);
    return out;
}

double RenderTiming::gpuTotal() const {
    double sum = inspect + more;
    for (double ms : draw) sum += ms;
    return sum;
}

void RenderTiming::blend(const RenderTiming& sample, double weight) {
    auto towards = [weight](double& value, double target) { value += (target - value) * weight; };
    towards(record, sample.record);
    towards(wait, sample.wait);
    towards(read, sample.read);
    if (!sample.gpu) return;
    if (!gpu || draw.size() != sample.draw.size()) {
        // The first sample with GPU times: nothing to move away from.
        gpu = true;
        draw = sample.draw;
        inspect = sample.inspect;
        more = sample.more;
        return;
    }
    for (size_t i = 0; i < draw.size(); i++) towards(draw[i], sample.draw[i]);
    towards(inspect, sample.inspect);
    towards(more, sample.more);
}

std::vector<std::string> Session::describeTiming(const RenderTiming& t) const {
    char text[256];
    std::vector<std::string> lines;
    snprintf(text, sizeof text, "render  %.2f ms per frame: record %.2f, submit and wait %.2f, read %.2f",
             t.total(), t.record, t.wait, t.read);
    lines.push_back(text);
    if (!t.gpu) return lines;
    snprintf(text, sizeof text, "GPU     %.2f ms:", t.gpuTotal());
    std::string line = text;
    for (size_t i = 0; i < t.draw.size() && i < passes.size(); i++) {
        if (project.hasPassList) snprintf(text, sizeof text, " draw %s %.2f,", passes[i].pass->name.c_str(), t.draw[i]);
        else snprintf(text, sizeof text, " draw %.2f,", t.draw[i]);
        line += text;
    }
    snprintf(text, sizeof text, " %s %.2f", readback_ == Readback::Summary ? "statistics" : "readback", t.inspect);
    line += text;
    if (t.more > 0) {
        snprintf(text, sizeof text, ", other %.2f", t.more);
        line += text;
    }
    lines.push_back(line);
    return lines;
}

namespace {

// Before the first frame nobody knows which watches are positions, so that
// frame draws a shape for each that could be one. Those that are not go.
void dropShapesOfOthers(Frame& frame) {
    auto other = [&](const Frame::Shape& shape) {
        if (shape.watch >= frame.watches.size()) return true;
        const WatchResult& seen = frame.watches[shape.watch];
        return seen.kind != WatchKind::Float || seen.components < 2;
    };
    frame.shapes.erase(std::remove_if(frame.shapes.begin(), frame.shapes.end(), other), frame.shapes.end());
}

} // namespace

std::vector<size_t> Session::shapesOf(size_t pass) const {
    std::vector<size_t> out;
    const SessionPass& state = passes[pass];
    const ShaderProgram& program = state.renderer->program();
    for (size_t i = 0; i < program.watches.size(); i++) {
        if (program.shapeSlot(i) < 0) continue;
        if (i < state.frame.watches.size()) {
            const WatchResult& seen = state.frame.watches[i];
            if (seen.kind != WatchKind::None && (seen.kind != WatchKind::Float || seen.components < 2)) continue;
        }
        out.push_back(i);
    }
    return out;
}

void Session::setShape(size_t pass, const std::string& watch) {
    SessionPass& state = passes[pass];
    state.shape = -1;
    if (watch.empty()) return;
    const ShaderProgram& program = state.renderer->program();
    const std::string asked = "\"shape\": \"" + watch + "\"";
    std::string can;
    for (size_t i = 0; i < program.watches.size(); i++)
        if (program.shapeSlot(i) >= 0) can += (can.empty() ? "'" : ", '") + program.watches[i].name + "'";
    for (size_t i = 0; i < program.watches.size() && state.shape < 0; i++)
        if (program.watches[i].name == watch && program.shapeSlot(i) >= 0) state.shape = (int)i;
    if (state.shape >= 0) return;
    for (auto& known : program.watches) {
        if (known.name != watch) continue;
        if (known.trigger) throw std::runtime_error(asked + " is a CAPTURE_IF, not a position");
        if (program.grid() || !known.carried)
            throw std::runtime_error(asked + " is watched in the " + known.stage() + " shader; a shape is a position "
                                     "watched in the last shader before the fragment shader" +
                                     (can.empty() ? "" : " (here: " + can + ")"));
        if (program.carrier == Stage::Mesh && !known.perVertex)
            throw std::runtime_error(asked + ": a mesh shader has to say which of its vertices a position is of, with "
                                     "WATCH_SHAPE_AT(vertex, x) in place of the watch");
        throw std::runtime_error(asked + ": gpuspy did not find where the " + stageName(program.carrier) +
                                 " shader hands over its SV_Position");
    }
    throw std::runtime_error(asked + ": the shader has no watch of that name" +
                             (can.empty() ? "" : "; the " + std::string(stageName(program.carrier)) +
                                                     " shader watches " + can));
}

FrameTime Session::timeOf(uint32_t frame) const {
    return {frame, (float)frame / project.fps, 1.0f / project.fps};
}

std::string Session::render(uint32_t frame, const std::function<void(VkCommandBuffer)>& more) {
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    const Clock::time_point started = Clock::now();
    Clock::time_point recorded;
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
            std::vector<double> values = source.values(time, *state.pass);
            state.renderer->setUniform(source.path, values);
            state.info.uniforms[source.path] = values;
        }
        if (state.renderer->program().shapes) {
            // A shape is seen with the pass's own camera.
            float rows[16] = {};
            int slot = -1;
            if (state.shape >= 0) {
                slot = state.renderer->program().shapeSlot((size_t)state.shape);
                const std::vector<double> viewProj = viewProjOf(state.pass->shapeCamera, state.pass->render.width,
                                                                state.pass->render.height);
                for (size_t i = 0; i < 16 && i < viewProj.size(); i++) rows[i] = (float)viewProj[i];
            }
            state.renderer->setShape(slot, rows);
            std::vector<Renderer::ShapeView> views;
            if (shapePictures) {
                const std::vector<double> viewProj = viewProjOf(state.pass->shapeCamera, state.pass->render.width,
                                                                state.pass->render.height);
                std::vector<size_t> wanted;
                for (size_t watch : shapesOf((size_t)(&state - passes.data())))
                    if (std::find(state.shapeViews.begin(), state.shapeViews.end(), watch) != state.shapeViews.end())
                        wanted.push_back(watch);
                // With the frame itself drawn as a shape, one more picture
                // shows what the shader makes of the mesh.
                if (state.shape >= 0) wanted.push_back(Renderer::kAsDrawn);
                for (size_t watch : wanted) {
                    Renderer::ShapeView view;
                    view.watch = watch;
                    for (size_t i = 0; i < 16 && i < viewProj.size(); i++) view.rows[i] = (float)viewProj[i];
                    views.push_back(view);
                }
            }
            state.renderer->setShapeViews(views);
        }
        for (auto& rays : state.rays) {
            std::vector<Mat4> places;
            for (const Placed* placed : rays.objects) places.push_back(modelMatrix(*placed, time));
            rays.scene->place(places);
        }
        renderers.push_back(state.renderer.get());
    }

    // The whole frame in one submit: every pass, then what is wanted of them.
    gpu_->submit([&](VkCommandBuffer cmd) {
        // What has moved is put where it is now before anything traces rays.
        for (auto& state : passes)
            for (auto& rays : state.rays) rays.scene->build(cmd);
        timer_->begin(cmd);
        for (auto& state : passes) {
            state.renderer->draw(cmd);
            timer_->mark(cmd);
        }
        if (readback_ == Readback::Full)
            for (auto& state : passes) state.renderer->copyFrame(cmd);
        else
            inspector_->recordStats(cmd, renderers);
        timer_->mark(cmd);
        if (more) {
            more(cmd);
            timer_->mark(cmd);
        }
        recorded = Clock::now();
    });
    const Clock::time_point done = Clock::now();

    std::string firedBy;
    for (size_t p = 0; p < passes.size(); p++) {
        SessionPass& state = passes[p];
        state.stats.clear();
        if (readback_ == Readback::Full) {
            state.frame = state.renderer->frame();
            dropShapesOfOthers(state.frame);
            for (auto& watch : state.frame.watches) state.stats.push_back(computeStats(watch));
        } else {
            state.frame = {};
            state.frame.width = state.pass->render.width;
            state.frame.height = state.pass->render.height;
            state.stats = inspector_->readStats(p, state.frame.watches);
        }
        state.shapeProblem.clear();
        if (state.shape >= 0 && (size_t)state.shape < state.frame.watches.size()) {
            const WatchResult& seen = state.frame.watches[(size_t)state.shape];
            if (seen.kind != WatchKind::None && (seen.kind != WatchKind::Float || seen.components < 2))
                state.shapeProblem = "the watch '" + seen.watch.name + "' is not a position: a shape needs a "
                                     "float2, float3 or float4";
        }
        for (size_t i = 0; i < state.frame.watches.size(); i++) {
            const Watch& watch = state.frame.watches[i].watch;
            if (watch.trigger && state.stats[i].fired && firedBy.empty())
                firedBy = (project.hasPassList ? state.pass->name + ": " : "") + "CAPTURE_IF(" + watch.name + ")";
        }
    }

    timing = {};
    timing.record = since(started, recorded);
    timing.wait = since(recorded, done);
    timing.read = since(done, Clock::now());
    const std::vector<double> spans = timer_->read();
    if (spans.size() >= passes.size() + 1) {
        timing.gpu = true;
        timing.draw.assign(spans.begin(), spans.begin() + passes.size());
        timing.inspect = spans[passes.size()];
        if (spans.size() > passes.size() + 1) timing.more = spans[passes.size() + 1];
    }
    return firedBy;
}

void Session::readAll() {
    gpu_->submit([&](VkCommandBuffer cmd) {
        for (auto& state : passes) state.renderer->copyFrame(cmd);
    });
    for (auto& state : passes) {
        state.frame = state.renderer->frame();
        dropShapesOfOthers(state.frame);
        state.stats.clear();
        for (auto& watch : state.frame.watches) state.stats.push_back(computeStats(watch));
    }
}

} // namespace gpuspy
