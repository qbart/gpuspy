#include "project.h"

#include "vecmath.h"

#include <json.hpp>
#include <stb_image.h>

#include <algorithm>
#include <cctype>
#include <cmath>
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

// "=sin(time)" -> the formula after the '='. Throws with `where` in front.
Formula readFormula(const std::string& text, const std::string& where) {
    try {
        return Formula(text.substr(1));
    } catch (const std::exception& e) {
        throw std::runtime_error(where + ": " + e.what());
    }
}

// Collects the components of a value, which may be nested lists (the rows of
// a matrix). `formulas` gets an entry per component, empty for plain numbers.
void flatten(const json& v, std::vector<double>& out, std::vector<Formula>& formulas, const std::string& where) {
    if (v.is_number()) out.push_back(v.get<double>()), formulas.emplace_back();
    else if (v.is_boolean()) out.push_back(v.get<bool>() ? 1 : 0), formulas.emplace_back();
    else if (v.is_string() && v.get_ref<const std::string&>().rfind('=', 0) == 0)
        out.push_back(0), formulas.push_back(readFormula(v.get<std::string>(), where));
    else if (v.is_array())
        for (auto& e : v) flatten(e, out, formulas, where);
    else
        throw std::runtime_error(where + " must be a number, a formula (\"=sin(time)\"), a list of those, "
                                         "or a string");
}

HexColour readColour(const json& v, const std::string& where) {
    HexColour colour;
    if (!v.is_string() || !parseHexColour(v.get<std::string>(), colour))
        throw std::runtime_error(where + " must be a colour written as \"#rgb\", \"#rrggbb\" or "
                                         "\"#rrggbbaa\"" + (v.is_string() ? ", not \"" + v.get<std::string>() + "\"" : ""));
    return colour;
}

void append(std::vector<double>& out, const Mat4& m) {
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) out.push_back(m.m[r][c]);
}

const float kDegrees = 3.14159265358979f / 180.0f;

Vec3 cameraPosition(const Camera& camera) {
    float yaw = camera.yaw * kDegrees, pitch = camera.pitch * kDegrees;
    Vec3 target{camera.target[0], camera.target[1], camera.target[2]};
    Vec3 offset{std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw)};
    return target + offset * camera.distance;
}

Mat4 viewOf(const Camera& camera) {
    return lookAt(cameraPosition(camera), {camera.target[0], camera.target[1], camera.target[2]}, {0, 1, 0});
}

Mat4 projOf(const Camera& camera, uint32_t width, uint32_t height) {
    return perspective(camera.fov * kDegrees, (float)width / (float)height, camera.nearPlane, camera.farPlane);
}


// One number for every axis, or a list with one for each: 2 or [2, 1, 2].
template <typename T, typename Ok>
void perAxis(Object& o, const char* key, T* out, uint32_t axes, const std::string& shape, const char* kind, Ok ok) {
    const json* v = o.get(key);
    if (!v) return;
    const std::string wanted = std::string("must be ") + kind + ", or a list of " + std::to_string(axes) +
                               " of them for a " + shape;
    if (!v->is_array()) {
        if (!ok(*v)) o.fail(key, wanted);
        for (uint32_t i = 0; i < axes; i++) out[i] = v->get<T>();
        return;
    }
    if (v->size() != axes) o.fail(key, wanted);
    for (uint32_t i = 0; i < axes; i++) {
        if (!ok((*v)[i])) o.fail(key, wanted);
        out[i] = (*v)[i].get<T>();
    }
}

// "mesh": a shape or a file by name, or a shape with what to make it with:
//   { "shape": "plane", "size": [8, 8], "segments": 200, "uvScale": 4 }
void readModel(Object& o, Placed& p, const std::string& where);

void readMesh(const json& v, Object& o, Placed& p, const std::string& directory, const std::string& where) {
    p.shape = {};
    p.meshFile.clear();
    p.objects.clear();
    if (v.is_array()) {
        // Several objects, each { "mesh": ..., "model": { ... } }.
        if (v.empty()) o.fail("mesh", "is an empty list; give it at least one { \"mesh\": ... }");
        std::string names;
        for (size_t i = 0; i < v.size(); i++) {
            const std::string at = where + ": mesh: object " + std::to_string(i);
            if (!v[i].is_object()) throw std::runtime_error(at + ": must be { \"mesh\": ..., \"model\": { ... } }");
            Object item(v[i], at);
            const json* mesh = item.get("mesh");
            if (!mesh) throw std::runtime_error(at + ": \"mesh\" is required");
            if (mesh->is_array()) item.fail("mesh", "must be one mesh; objects cannot hold objects");
            Placed object;
            readMesh(*mesh, item, object, directory, at);
            readModel(item, object, at);
            item.finish();
            if (object.meshFile.empty() && object.shape.shape == "fullscreen")
                item.fail("mesh", "cannot be the fullscreen triangle, which is no object in the scene");
            if (object.model.spinY != 0)
                throw std::runtime_error(at + ": model: \"spinY\" turns the whole pass; an object is put in "
                                              "place once, so give it \"rotateY\", and \"spinY\" the pass's model");
            names += (names.empty() ? "" : ", ") + object.mesh;
            p.objects.push_back(std::move(object));
        }
        p.shape.shape.clear();
        p.mesh = std::to_string(p.objects.size()) + (p.objects.size() == 1 ? " object (" : " objects (") + names + ")";
        return;
    }
    if (v.is_string()) {
        p.mesh = v.get<std::string>();
        if (isMeshFile(p.mesh)) p.meshFile = (std::filesystem::path(directory) / p.mesh).lexically_normal().string();
        else p.shape.shape = p.mesh;
        return;
    }
    if (!v.is_object()) o.fail("mesh", "must be the name of a shape, a mesh file, or an object with a \"shape\"");

    Object m(v, where + ": mesh");
    MeshShape& shape = p.shape;
    std::string known;
    for (auto& name : shapeNames()) known += (known.empty() ? "" : ", ") + name;
    if (!m.get("shape")) throw std::runtime_error(where + ": mesh: \"shape\" is required (" + known + ")");
    m.text("shape", shape.shape);
    if (isMeshFile(shape.shape))
        m.fail("shape", "is a built-in shape (" + known + "); a mesh file is written without the braces: "
                        "\"mesh\": \"" + shape.shape + "\"");
    if (std::find(shapeNames().begin(), shapeNames().end(), shape.shape) == shapeNames().end())
        m.fail("shape", "must be one of " + known + ", not \"" + shape.shape + "\"");

    const bool sphere = shape.shape == "sphere";
    const uint32_t axes = shape.shape == "cube" ? 3 : shape.shape == "fullscreen" ? 0 : 2;
    auto positive = [](const json& n) { return n.is_number() && n.get<double>() > 0 && std::isfinite(n.get<double>()); };
    auto whole = [](const json& n) { return n.is_number_unsigned() && n.get<uint64_t>() >= 1 && n.get<uint64_t>() <= 100000; };
    auto anyNumber = [](const json& n) { return n.is_number(); };

    if (axes == 0) {
        for (const char* key : {"size", "radius", "segments", "uvScale"})
            if (m.get(key)) m.fail(key, "means nothing to the fullscreen triangle, which always covers the picture");
    } else if (sphere) {
        if (m.get("size")) m.fail("size", "is not what a sphere has; give it a \"radius\"");
        if (auto* radius = m.get("radius")) {
            if (!positive(*radius)) m.fail("radius", "must be a number above zero");
            shape.radius = radius->get<float>();
        }
        // One number is how many segments go around; half as many go from pole to pole.
        const json* segments = m.get("segments");
        if (segments && whole(*segments)) {
            shape.segments[0] = segments->get<uint32_t>();
            shape.segments[1] = std::max(2u, shape.segments[0] / 2);
        } else {
            perAxis(m, "segments", shape.segments, 2, "sphere (around it, and from pole to pole)",
                    "a whole number of 1 or more", whole);
        }
        if (segments && (shape.segments[0] < 3 || shape.segments[1] < 2))
            m.fail("segments", "must be at least 3 around a sphere and 2 from pole to pole");
    } else {
        if (m.get("radius")) m.fail("radius", "is what a sphere has; a " + shape.shape + " has a \"size\"");
        perAxis(m, "size", shape.size, axes, shape.shape, "a number above zero", positive);
        perAxis(m, "segments", shape.segments, axes, shape.shape, "a whole number of 1 or more", whole);
    }
    if (axes) perAxis(m, "uvScale", shape.uvScale, 2, "texture's two directions", "a number", anyNumber);
    m.finish();
    p.mesh = shape.describe();
}

// Reads "model": where the mesh is put.
void readModel(Object& o, Placed& p, const std::string& where) {
    if (auto* model = o.get("model")) {
        Object m(*model, where + ": model");
        m.numbers("position", p.model.position);
        m.numbers("rotate", p.model.rotate);
        m.number("rotateY", p.model.rotateY);
        m.number("spinY", p.model.spinY);
        m.number("scale", p.model.scale);
        if (auto* fit = m.get("fit")) {
            if (!fit->is_boolean()) m.fail("fit", "must be true or false");
            p.model.fit = fit->get<bool>();
        }
        m.finish();
    }
}

// Reads the settings a pass can have. Only keys that are present change `p`,
// so the same function reads the project-wide defaults and each pass on top.
void readPass(Object& o, Pass& p, const std::string& directory, const std::string& where) {
    std::string shader;
    o.text("shader", shader);
    if (!shader.empty()) p.shader = (std::filesystem::path(directory) / shader).lexically_normal().string();
    if (auto* mesh = o.get("mesh")) readMesh(*mesh, o, p, directory, where);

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
    o.text("shape", p.shapeWatch);
    if (auto* wireframe = o.get("wireframe")) {
        if (!wireframe->is_boolean()) o.fail("wireframe", "must be true or false");
        p.render.wireframe = wireframe->get<bool>();
    }
    if (auto* depth = o.get("rayDepth")) {
        if (!depth->is_number_unsigned() || depth->get<uint64_t>() < 1 || depth->get<uint64_t>() > 1000)
            o.fail("rayDepth", "must be a whole number of 1 or more");
        p.render.rayDepth = depth->get<uint32_t>();
    }

    if (auto* meshlets = o.get("meshlets")) {
        Object m(*meshlets, where + ": meshlets");
        auto count = [&](const char* key, uint32_t& out, uint32_t most) {
            const json* v = m.get(key);
            if (!v) return;
            if (!v->is_number_unsigned() || v->get<uint64_t>() < 3 || v->get<uint64_t>() > most)
                m.fail(key, "must be a whole number from 3 to " + std::to_string(most));
            out = v->get<uint32_t>();
        };
        count("vertices", p.meshletVertices, 256);
        count("triangles", p.meshletTriangles, 100000);
        m.finish();
    }
    if (auto* groups = o.get("groups")) {
        if (!groups->is_number_unsigned() || groups->get<uint64_t>() < 1 || groups->get<uint64_t>() > 0xffffffffull)
            o.fail("groups", "must be a whole number of 1 or more");
        p.meshGroups = groups->get<uint32_t>();
    }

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
    p.shapeCamera = p.camera;
    readModel(o, p, where);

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
            // A string says what it is by how it starts: "=" a formula,
            // "#" a colour, "@" a built-in value; anything else is a name.
            auto name = [&](const json& value, const std::string& where) {
                const std::string text = value.get<std::string>();
                if (text.rfind('#', 0) == 0) b.colour = readColour(value, where), b.isColour = true;
                else b.text = text;
            };
            // What rays can hit: a mesh, or a list of them.
            auto rayObject = [&](const json& value, const std::string& where) {
                RayObject object;
                if (value.is_string()) {
                    object.from = value.get<std::string>();
                    std::string pass;
                    if (!parsePassMesh(object.from, pass))
                        throw std::runtime_error(where + ": \"" + object.from + "\" is no mesh; write \"@mesh\" for "
                                                 "the mesh of the pass itself, \"<pass>.mesh\" for that of "
                                                 "another, or { \"mesh\": ... } for one of its own");
                } else {
                    Object placed(value, where);
                    const json* mesh = placed.get("mesh");
                    if (!mesh) throw std::runtime_error(where + ": \"mesh\" is required");
                    readMesh(*mesh, placed, object.own, directory, where);
                    readModel(placed, object.own, where);
                    for (auto [key, name] : {std::pair<const char*, std::string*>{"hit", &object.hit}, {"anyHit", &object.anyHit}})
                        if (auto* shader = placed.get(key)) {
                            if (!shader->is_string() || shader->get<std::string>().empty())
                                placed.fail(key, "must be the name of a shader's entry point");
                            *name = shader->get<std::string>();
                        }
                    placed.finish();
                }
                b.objects.push_back(std::move(object));
            };
            bool list = v.is_array() && !v.empty();
            if (list)
                for (auto& item : v)
                    list = list && (item.is_object() || (item.is_string() && item.get_ref<const std::string&>().rfind('=', 0) != 0));
            if (list) {
                for (size_t i = 0; i < v.size(); i++) rayObject(v[i], at + ": object " + std::to_string(i));
            } else if (v.is_object() && v.contains("mesh")) {
                rayObject(v, at);
            } else if (v.is_string() && v.get_ref<const std::string&>().rfind('=', 0) != 0) {
                name(v, at);
            } else if (v.is_object()) {
                Object t(v, at);
                const json* texture = t.get("texture");
                const json* gradient = t.get("gradient");
                if (!texture == !gradient)
                    throw std::runtime_error(at + ": give either \"texture\" or \"gradient\"");
                if (texture) {
                    if (!texture->is_string() || texture->get<std::string>().empty())
                        t.fail("texture", "must be a texture name, an image file or a colour");
                    name(*texture, at + ": \"texture\"");
                } else {
                    if (!gradient->is_array() || gradient->size() < 2)
                        t.fail("gradient", "must be a list of two or more colours");
                    for (auto& stop : *gradient) b.gradient.push_back(readColour(stop, at + ": each colour of \"gradient\""));
                    b.wrap = Wrap::Clamp;
                }
                if (auto* srgb = t.get("srgb")) {
                    if (!srgb->is_boolean()) t.fail("srgb", "must be true or false");
                    b.srgb = srgb->get<bool>();
                }
                std::string wrap;
                t.text("wrap", wrap);
                if (wrap == "repeat" || wrap == "clamp") b.wrap = wrap == "clamp" ? Wrap::Clamp : Wrap::Repeat, b.wrapGiven = true;
                else if (t.get("wrap")) t.fail("wrap", "must be repeat or clamp");
                t.finish();
            } else {
                flatten(v, b.numbers, b.formulas, at);
                bool any = false;
                for (auto& formula : b.formulas) any = any || !formula.empty();
                if (!any) b.formulas.clear();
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
            pass.ownCamera = o.get("camera") != nullptr;
            pass.ownModel = o.get("model") != nullptr;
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
        "modelViewProj", "invViewProj", "cameraPosition", "meshletCount"};
    return names;
}

std::vector<double> builtinValue(const Pass& p, const FrameTime& t, const std::string& name) {
    if (name == "time") return {t.time};
    if (name == "deltaTime") return {t.deltaTime};
    if (name == "frame") return {(double)t.frame};
    if (name == "resolution") return {(double)p.render.width, (double)p.render.height};
    // (A session works this one out once and keeps it.)
    if (name == "meshletCount")
        return {(double)buildMeshlets(loadPassMesh(p), p.meshletVertices ? p.meshletVertices : 64,
                                      p.meshletTriangles ? p.meshletTriangles : 124).count()};

    Vec3 eye = cameraPosition(p.camera);
    if (name == "cameraPosition") return {eye.x, eye.y, eye.z};

    Mat4 model = modelMatrix(p, t);
    Mat4 view = viewOf(p.camera);
    Mat4 proj = projOf(p.camera, p.render.width, p.render.height);
    std::vector<double> out;
    if (name == "model") append(out, model);
    else if (name == "view") append(out, view);
    else if (name == "proj") append(out, proj);
    else if (name == "viewProj") append(out, proj * view);
    else if (name == "modelViewProj") append(out, proj * view * model);
    else if (name == "invViewProj") append(out, inverse(proj * view));
    else {
        std::string known;
        for (auto& n : builtinNames()) known += (known.empty() ? "@" : ", @") + n;
        throw std::runtime_error("unknown built-in value '@" + name + "' (available: " + known + ")");
    }
    return out;
}

std::vector<double> viewProjOf(const Camera& camera, uint32_t width, uint32_t height) {
    std::vector<double> out;
    append(out, projOf(camera, width, height) * viewOf(camera));
    return out;
}

void meshFilesOf(const Placed& placed, std::vector<std::string>& files) {
    if (!placed.meshFile.empty()) files.push_back(placed.meshFile);
    for (auto& object : placed.objects) meshFilesOf(object, files);
}

namespace {

// The objects of a "mesh" list, each moved where its model puts it, as one
// mesh. A stream that only some of them have is zero for the others; the
// "object" stream says which of them each vertex is of, 0 for the first.
MeshData joinObjects(const Placed& placed) {
    std::vector<MeshData> parts;
    std::vector<std::string> names; // of the streams, in the order they are first met
    for (auto& object : placed.objects) {
        MeshData part = loadPassMesh(object);
        const Mat4 m = modelMatrix(object, FrameTime{});
        auto apply = [&](float* v, float w) {
            const float x = v[0], y = v[1], z = v[2];
            for (int r = 0; r < 3; r++) v[r] = m.m[r][0] * x + m.m[r][1] * y + m.m[r][2] * z + m.m[r][3] * w;
        };
        for (auto& stream : part.streams) {
            const bool point = stream.name == "position";
            const bool direction = stream.name == "normal" || stream.name == "tangent";
            if (stream.components >= 3 && (point || direction))
                for (uint32_t i = 0; i < part.vertexCount; i++) {
                    float* v = &stream.data[(size_t)i * stream.components];
                    apply(v, point ? 1.0f : 0.0f);
                    // The model only turns and scales evenly, so a direction
                    // needs nothing more than its length back.
                    if (direction) {
                        Vec3 n = normalize({v[0], v[1], v[2]});
                        v[0] = n.x, v[1] = n.y, v[2] = n.z;
                    }
                }
            if (stream.name != "object" && std::find(names.begin(), names.end(), stream.name) == names.end())
                names.push_back(stream.name);
        }
        // A mirroring scale turns the triangles inside out; turn them back.
        if (object.model.scale < 0)
            for (size_t i = 0; i + 2 < part.indices.size(); i += 3) std::swap(part.indices[i + 1], part.indices[i + 2]);
        parts.push_back(std::move(part));
    }

    MeshData out;
    for (auto& name : names) {
        MeshStream stream{name, 0, {}};
        for (auto& part : parts)
            if (const MeshStream* found = part.find(name)) stream.components = std::max(stream.components, found->components);
        out.streams.push_back(std::move(stream));
    }
    out.streams.push_back({"object", 1, {}});
    for (size_t k = 0; k < parts.size(); k++) {
        const MeshData& part = parts[k];
        const uint32_t first = out.vertexCount;
        for (auto& stream : out.streams) {
            if (stream.name == "object") {
                stream.data.insert(stream.data.end(), part.vertexCount, (float)k);
                continue;
            }
            const MeshStream* found = part.find(stream.name);
            for (uint32_t i = 0; i < part.vertexCount; i++)
                for (uint32_t c = 0; c < stream.components; c++)
                    stream.data.push_back(found && c < found->components ? found->data[(size_t)i * found->components + c]
                                                                          : 0.0f);
        }
        for (uint32_t index : part.indices) out.indices.push_back(first + index);
        out.vertexCount += part.vertexCount;
        for (auto& note : part.notes) {
            const std::string line = "object " + std::to_string(k) + " (" + placed.objects[k].mesh + "): " + note;
            out.notes.push_back(line);
        }
    }
    return out;
}

} // namespace

MeshData loadPassMesh(const Placed& placed) {
    if (!placed.objects.empty()) return joinObjects(placed);
    // One mesh is object 0, so that a shader written for several runs on it.
    auto single = [](MeshData mesh) {
        if (!mesh.find("object")) mesh.streams.push_back({"object", 1, std::vector<float>(mesh.vertexCount, 0.0f)});
        return mesh;
    };
    if (placed.meshFile.empty()) return single(makeMesh(placed.shape));
    MeshData mesh = single(loadMesh(placed.meshFile));
    if (placed.model.fit) {
        float scale = fitToUnitSphere(mesh);
        char text[160];
        snprintf(text, sizeof text, "centred and scaled by %.4g to fit the view; set \"fit\": false "
                                    "under \"model\" to keep its own size and position", scale);
        mesh.notes.push_back(text);
    }
    return mesh;
}

Mat4 modelMatrix(const Placed& placed, const FrameTime& t) {
    const Model& m = placed.model;
    return translation({m.position[0], m.position[1], m.position[2]}) *
           rotationY((m.rotateY + m.spinY * t.time) * kDegrees) * rotationZ(m.rotate[2] * kDegrees) *
           rotationY(m.rotate[1] * kDegrees) * rotationX(m.rotate[0] * kDegrees) * scaling(m.scale);
}

bool parsePassMesh(const std::string& text, std::string& pass) {
    pass.clear();
    if (text == "@mesh") return true;
    const std::string ending = ".mesh";
    if (text.size() <= ending.size() || text.compare(text.size() - ending.size(), ending.size(), ending)) return false;
    pass = text.substr(0, text.size() - ending.size());
    return true;
}

double srgbToLinear(double v) {
    return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}

double linearToSrgb(double v) {
    return v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1 / 2.4) - 0.055;
}

bool parseHexColour(const std::string& text, HexColour& out) {
    const size_t digits = text.size() - 1;
    if (text.empty() || text[0] != '#' || (digits != 3 && digits != 4 && digits != 6 && digits != 8)) return false;
    int nibbles[8];
    for (size_t i = 0; i < digits; i++) {
        const char c = text[i + 1];
        if (c >= '0' && c <= '9') nibbles[i] = c - '0';
        else if (c >= 'a' && c <= 'f') nibbles[i] = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') nibbles[i] = c - 'A' + 10;
        else return false;
    }
    out = {};
    const bool brief = digits <= 4; // one digit per channel, each standing for two
    const size_t channels = brief ? digits : digits / 2;
    for (size_t c = 0; c < channels; c++)
        out.rgba[c] = (uint8_t)(brief ? nibbles[c] * 17 : nibbles[c * 2] * 16 + nibbles[c * 2 + 1]);
    out.hasAlpha = channels == 4;
    return true;
}

std::string HexColour::text() const {
    char out[16];
    if (hasAlpha) snprintf(out, sizeof out, "#%02x%02x%02x%02x", rgba[0], rgba[1], rgba[2], rgba[3]);
    else snprintf(out, sizeof out, "#%02x%02x%02x", rgba[0], rgba[1], rgba[2]);
    return out;
}

std::vector<double> HexColour::linear() const {
    return {srgbToLinear(rgba[0] / 255.0), srgbToLinear(rgba[1] / 255.0), srgbToLinear(rgba[2] / 255.0),
            rgba[3] / 255.0};
}

std::string InputBinding::describe() const {
    if (!objects.empty()) {
        std::string out;
        for (auto& object : objects) out += (out.empty() ? "" : ", ") + object.describe();
        return out;
    }
    if (isColour) return colour.text();
    if (!gradient.empty()) {
        std::string out = "gradient";
        for (auto& stop : gradient) out += " " + stop.text();
        return out;
    }
    return text;
}

std::string textureFile(const Project& project, const InputBinding& input) {
    const std::string& spec = input.text;
    if (spec.empty() || spec == "white" || spec == "black" || spec == "checker" || spec == "uv") return {};
    return (std::filesystem::path(project.directory) / spec).string();
}

TextureData loadTexture(const Project& project, const InputBinding& input) {
    const std::string& spec = input.text;
    TextureData t;
    t.srgb = input.srgb;
    if (input.isColour) {
        t.width = t.height = 1;
        t.rgba.assign(input.colour.rgba, input.colour.rgba + 4);
        return t;
    }
    if (!input.gradient.empty()) {
        // One row, the first colour in the leftmost pixel and the last in the
        // rightmost, the others spread evenly between them.
        const uint32_t width = 256;
        const size_t spans = input.gradient.size() - 1;
        t.width = width, t.height = 1;
        t.rgba.resize((size_t)width * 4);
        for (uint32_t x = 0; x < width; x++) {
            const double at = (double)x / (width - 1) * (double)spans;
            const size_t left = std::min((size_t)at, spans - 1);
            const double mix = at - (double)left;
            const HexColour& a = input.gradient[left];
            const HexColour& b = input.gradient[left + 1];
            for (int c = 0; c < 4; c++)
                t.rgba[(size_t)x * 4 + c] = (uint8_t)std::lround(a.rgba[c] + (b.rgba[c] - a.rgba[c]) * mix);
        }
        return t;
    }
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
        std::string file = textureFile(project, input);
        int w = 0, h = 0, channels = 0;
        stbi_uc* data = stbi_load(file.c_str(), &w, &h, &channels, 4);
        if (!data)
            throw std::runtime_error("cannot load texture '" + file + "' (" + stbi_failure_reason() +
                                     "); built-in textures are white, black, checker and uv, and a "
                                     "texture can also be a colour (\"#rrggbb\") or a gradient");
        t.width = (uint32_t)w;
        t.height = (uint32_t)h;
        t.rgba.assign(data, data + (size_t)w * h * 4);
        stbi_image_free(data);
    }
    return t;
}

} // namespace gpuspy
