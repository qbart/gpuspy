#include "project.h"

#include "vecmath.h"

#include <json.hpp>
#include <stb_image.h>

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>

using nlohmann::json;

namespace gpuspy {
namespace {

// Wraps a JSON object and remembers which keys were read, so that unknown
// keys (usually typos) can be reported instead of silently ignored.
class Object {
public:
    Object(const json& j, std::string where) : j_(j), where_(std::move(where)) {
        if (!j.is_object()) throw std::runtime_error(where_ + " must be an object");
    }

    const json* get(const char* key) {
        seen_.insert(key);
        auto it = j_.find(key);
        return it == j_.end() ? nullptr : &*it;
    }

    void number(const char* key, float& out) {
        if (auto* v = get(key)) {
            if (!v->is_number()) fail(key, "must be a number");
            out = v->get<float>();
        }
    }

    void count(const char* key, uint32_t& out) {
        if (auto* v = get(key)) {
            if (!v->is_number_unsigned() || v->get<uint64_t>() == 0)
                fail(key, "must be a positive whole number");
            out = v->get<uint32_t>();
        }
    }

    void text(const char* key, std::string& out) {
        if (auto* v = get(key)) {
            if (!v->is_string()) fail(key, "must be a string");
            out = v->get<std::string>();
        }
    }

    template <size_t N> void numbers(const char* key, float (&out)[N]) {
        if (auto* v = get(key)) {
            if (!v->is_array() || v->size() != N) fail(key, "must be " + std::to_string(N) + " numbers");
            for (size_t i = 0; i < N; i++) {
                if (!(*v)[i].is_number()) fail(key, "must be " + std::to_string(N) + " numbers");
                out[i] = (*v)[i].get<float>();
            }
        }
    }

    [[noreturn]] void fail(const std::string& key, const std::string& problem) {
        throw std::runtime_error(where_ + ": \"" + key + "\" " + problem);
    }

    void finish() {
        for (auto it = j_.begin(); it != j_.end(); ++it)
            if (!seen_.count(it.key()))
                throw std::runtime_error(where_ + ": unknown key \"" + it.key() + "\"");
    }

private:
    const json& j_;
    std::string where_;
    std::set<std::string> seen_;
};

void flatten(const json& v, std::vector<double>& out, const std::string& where) {
    if (v.is_number()) out.push_back(v.get<double>());
    else if (v.is_boolean()) out.push_back(v.get<bool>() ? 1 : 0);
    else if (v.is_array())
        for (auto& e : v) flatten(e, out, where);
    else throw std::runtime_error(where + " must be a number, a list of numbers, or a string");
}

void append(std::vector<double>& out, const Mat4& m) {
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) out.push_back(m.m[r][c]);
}

const float kDegrees = 3.14159265358979f / 180.0f;

Vec3 cameraPosition(const Pass& p) {
    float yaw = p.camera.yaw * kDegrees, pitch = p.camera.pitch * kDegrees;
    Vec3 target{p.camera.target[0], p.camera.target[1], p.camera.target[2]};
    Vec3 offset{std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw)};
    return target + offset * p.camera.distance;
}


// Reads the settings a pass can have. Only keys that are present change `p`,
// so the same function reads the project-wide defaults and each pass on top.
void readPass(Object& o, Pass& p, const std::string& directory, const std::string& where) {
    std::string shader;
    o.text("shader", shader);
    if (!shader.empty()) p.shader = (std::filesystem::path(directory) / shader).lexically_normal().string();
    if (o.get("mesh")) {
        o.text("mesh", p.mesh);
        p.meshFile = isMeshFile(p.mesh)
                         ? (std::filesystem::path(directory) / p.mesh).lexically_normal().string()
                         : std::string();
    }

    if (auto* size = o.get("size")) {
        if (!size->is_array() || size->size() != 2 || !(*size)[0].is_number_unsigned() ||
            !(*size)[1].is_number_unsigned() || (*size)[0] == 0 || (*size)[1] == 0)
            o.fail("size", "must be [width, height]");
        p.render.width = (*size)[0];
        p.render.height = (*size)[1];
    }

    std::string format, cull, layout;
    o.text("colorFormat", format);
    if (format == "rgba8") p.render.colorFormat = ColorFormat::Rgba8;
    else if (format == "rgba8_srgb") p.render.colorFormat = ColorFormat::Rgba8Srgb;
    else if (format == "rgba32f") p.render.colorFormat = ColorFormat::Rgba32f;
    else if (!format.empty()) o.fail("colorFormat", "must be rgba8, rgba8_srgb or rgba32f");
    o.text("cull", cull);
    if (cull == "none") p.render.cull = CullMode::None;
    else if (cull == "back") p.render.cull = CullMode::Back;
    else if (cull == "front") p.render.cull = CullMode::Front;
    else if (!cull.empty()) o.fail("cull", "must be none, back or front");
    o.text("matrixLayout", layout);
    if (layout == "row" || layout == "column") p.columnMajor = layout == "column";
    else if (!layout.empty()) o.fail("matrixLayout", "must be row or column");
    o.numbers("clearColor", p.render.clearColor);

    if (auto* camera = o.get("camera")) {
        Object c(*camera, where + ": camera");
        c.numbers("target", p.camera.target);
        c.number("distance", p.camera.distance);
        c.number("yaw", p.camera.yaw);
        c.number("pitch", p.camera.pitch);
        c.number("fov", p.camera.fov);
        c.number("near", p.camera.nearPlane);
        c.number("far", p.camera.farPlane);
        c.finish();
    }
    if (auto* model = o.get("model")) {
        Object m(*model, where + ": model");
        m.number("rotateY", p.model.rotateY);
        m.number("spinY", p.model.spinY);
        m.number("scale", p.model.scale);
        if (auto* fit = m.get("fit")) {
            if (!fit->is_boolean()) m.fail("fit", "must be true or false");
            p.model.fit = fit->get<bool>();
        }
        m.finish();
    }

    if (auto* vertex = o.get("vertex")) {
        if (!vertex->is_object()) o.fail("vertex", "must be an object");
        for (auto it = vertex->begin(); it != vertex->end(); ++it) {
            if (!it.value().is_string()) o.fail("vertex", "values must be mesh attribute names");
            p.render.vertexMap[it.key()] = it.value().get<std::string>();
        }
    }

    if (auto* inputs = o.get("inputs")) {
        if (!inputs->is_object()) o.fail("inputs", "must be an object");
        for (auto it = inputs->begin(); it != inputs->end(); ++it) {
            InputBinding b;
            b.path = it.key();
            std::string at = where + ": inputs: \"" + b.path + "\"";
            const json& v = it.value();
            if (v.is_string()) {
                b.text = v.get<std::string>();
            } else if (v.is_object()) {
                Object t(v, at);
                t.text("texture", b.text);
                if (b.text.empty()) throw std::runtime_error(at + ": \"texture\" is required");
                if (auto* srgb = t.get("srgb")) {
                    if (!srgb->is_boolean()) t.fail("srgb", "must be true or false");
                    b.srgb = srgb->get<bool>();
                }
                t.finish();
            } else {
                flatten(v, b.numbers, at);
            }
            p.inputs.push_back(std::move(b));
        }
    }
}

} // namespace

const Pass* Project::findPass(const std::string& name) const {
    for (auto& pass : passes)
        if (pass.name == name) return &pass;
    return nullptr;
}

Project loadProject(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open project '" + path + "'");
    json j;
    try {
        j = json::parse(file, nullptr, true, /*ignore_comments=*/true);
    } catch (const json::parse_error& e) {
        throw std::runtime_error(path + ": " + e.what());
    }

    Project p;
    p.file = path;
    p.directory = std::filesystem::absolute(path).parent_path().string();

    // The top level is either the one pass of the project, or the settings
    // every pass in "passes" starts from.
    Object root(j, path);
    Pass top;
    readPass(root, top, p.directory, path);
    root.count("frames", p.frames);
    root.number("fps", p.fps);
    if (p.fps <= 0) root.fail("fps", "must be greater than zero");

    if (auto* passes = root.get("passes")) {
        if (!passes->is_array() || passes->empty()) root.fail("passes", "must be a list of passes");
        for (const char* key : {"shader", "inputs", "vertex"})
            if (j.contains(key))
                root.fail(key, "belongs inside a pass when the project has \"passes\"");
        p.hasPassList = true;
        for (size_t i = 0; i < passes->size(); i++) {
            std::string where = path + ": pass " + std::to_string(i + 1);
            Object o((*passes)[i], where);
            Pass pass = top;
            pass.name = "pass" + std::to_string(i + 1);
            o.text("name", pass.name);
            where = path + ": pass \"" + pass.name + "\"";
            bool plain = !pass.name.empty();
            for (char c : pass.name) plain = plain && (std::isalnum((unsigned char)c) || c == '_' || c == '-');
            if (!plain) o.fail("name", "may only contain letters, digits, _ and -");
            if (p.findPass(pass.name)) o.fail("name", "is used by more than one pass");
            readPass(o, pass, p.directory, where);
            if (pass.shader.empty()) throw std::runtime_error(where + ": \"shader\" is required");
            o.finish();
            p.passes.push_back(std::move(pass));
        }
    } else {
        if (top.shader.empty()) throw std::runtime_error(path + ": \"shader\" is required");
        p.passes.push_back(std::move(top));
    }
    root.finish();
    return p;
}

bool parsePassOutput(const std::string& text, std::string& pass, bool& depth) {
    size_t dot = text.rfind('.');
    if (dot == std::string::npos || dot == 0) return false;
    std::string output = text.substr(dot + 1);
    if (output != "color" && output != "depth") return false;
    pass = text.substr(0, dot);
    depth = output == "depth";
    return true;
}

const std::vector<std::string>& builtinNames() {
    static const std::vector<std::string> names = {
        "time", "deltaTime", "frame", "resolution", "model", "view", "proj", "viewProj",
        "modelViewProj", "cameraPosition"};
    return names;
}

std::vector<double> builtinValue(const Pass& p, const FrameTime& t, const std::string& name) {
    if (name == "time") return {t.time};
    if (name == "deltaTime") return {t.deltaTime};
    if (name == "frame") return {(double)t.frame};
    if (name == "resolution") return {(double)p.render.width, (double)p.render.height};

    Vec3 eye = cameraPosition(p);
    if (name == "cameraPosition") return {eye.x, eye.y, eye.z};

    Mat4 model = rotationY((p.model.rotateY + p.model.spinY * t.time) * kDegrees) * scaling(p.model.scale);
    Mat4 view = lookAt(eye, {p.camera.target[0], p.camera.target[1], p.camera.target[2]}, {0, 1, 0});
    Mat4 proj = perspective(p.camera.fov * kDegrees, (float)p.render.width / (float)p.render.height,
                            p.camera.nearPlane, p.camera.farPlane);
    std::vector<double> out;
    if (name == "model") append(out, model);
    else if (name == "view") append(out, view);
    else if (name == "proj") append(out, proj);
    else if (name == "viewProj") append(out, proj * view);
    else if (name == "modelViewProj") append(out, proj * view * model);
    else {
        std::string known;
        for (auto& n : builtinNames()) known += (known.empty() ? "@" : ", @") + n;
        throw std::runtime_error("unknown built-in value '@" + name + "' (available: " + known + ")");
    }
    return out;
}

MeshData loadPassMesh(const Pass& pass) {
    if (pass.meshFile.empty()) return makeMesh(pass.mesh);
    MeshData mesh = loadMesh(pass.meshFile);
    if (pass.model.fit) {
        float scale = fitToUnitSphere(mesh);
        char text[160];
        snprintf(text, sizeof text, "centred and scaled by %.4g to fit the view; set \"fit\": false "
                                    "under \"model\" to keep its own size and position", scale);
        mesh.notes.push_back(text);
    }
    return mesh;
}

std::string textureFile(const Project& project, const std::string& spec) {
    if (spec == "white" || spec == "black" || spec == "checker" || spec == "uv") return {};
    return (std::filesystem::path(project.directory) / spec).string();
}

TextureData loadTexture(const Project& project, const std::string& spec, bool srgb) {
    TextureData t;
    t.srgb = srgb;
    auto fill = [&](uint32_t size, auto&& pixel) {
        t.width = t.height = size;
        t.rgba.resize((size_t)size * size * 4);
        for (uint32_t y = 0; y < size; y++)
            for (uint32_t x = 0; x < size; x++) pixel(x, y, &t.rgba[((size_t)y * size + x) * 4]);
    };
    auto set = [](uint8_t* px, int r, int g, int b) {
        px[0] = (uint8_t)r, px[1] = (uint8_t)g, px[2] = (uint8_t)b, px[3] = 255;
    };
    if (spec == "white") {
        fill(1, [&](uint32_t, uint32_t, uint8_t* px) { set(px, 255, 255, 255); });
    } else if (spec == "black") {
        fill(1, [&](uint32_t, uint32_t, uint8_t* px) { set(px, 0, 0, 0); });
    } else if (spec == "checker") {
        fill(256, [&](uint32_t x, uint32_t y, uint8_t* px) {
            bool light = ((x / 32) + (y / 32)) % 2 == 0;
            light ? set(px, 230, 230, 230) : set(px, 60, 90, 160);
        });
    } else if (spec == "uv") {
        fill(256, [&](uint32_t x, uint32_t y, uint8_t* px) { set(px, (int)x, (int)y, 0); });
    } else {
        std::string file = textureFile(project, spec);
        int w = 0, h = 0, channels = 0;
        stbi_uc* data = stbi_load(file.c_str(), &w, &h, &channels, 4);
        if (!data)
            throw std::runtime_error("cannot load texture '" + file + "' (" + stbi_failure_reason() +
                                     "); built-in textures are white, black, checker and uv");
        t.width = (uint32_t)w;
        t.height = (uint32_t)h;
        t.rgba.assign(data, data + (size_t)w * h * 4);
        stbi_image_free(data);
    }
    return t;
}

} // namespace gpuspy
