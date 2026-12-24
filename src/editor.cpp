#include "editor.h"

#include "mesh.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace gpuspy {
namespace {

std::string lower(std::string text) {
    for (char& c : text) c = (char)std::tolower((unsigned char)c);
    return text;
}

// The last part of an input's name, in lower case and without the prefixes
// shader writers put in front: "camera.u_viewProj" gives "viewproj".
std::string baseName(const std::string& path) {
    std::string name = lower(path.substr(path.find_last_of('.') == std::string::npos ? 0 : path.find_last_of('.') + 1));
    for (const char* prefix : {"u_", "g_", "m_", "in_"})
        if (name.rfind(prefix, 0) == 0 && name.size() > std::strlen(prefix)) name = name.substr(std::strlen(prefix));
    return name;
}

bool contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

bool oneOf(const std::string& name, std::initializer_list<const char*> names) {
    for (const char* n : names)
        if (name == n) return true;
    return false;
}

bool looksLikeColour(const std::string& name) {
    for (const char* part : {"color", "colour", "tint", "albedo"})
        if (contains(name, part)) return true;
    return false;
}

std::string readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// Whether a value of an input reads from the pass `name`: "scene.color",
// "@scene.viewProj", "scene.mesh", also inside lists and objects.
bool readsPass(const Json& v, const std::string& name) {
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        return s == name + ".color" || s == name + ".depth" || s == name + ".mesh" || s.rfind("@" + name + ".", 0) == 0;
    }
    if (v.is_structured())
        for (auto& item : v)
            if (readsPass(item, name)) return true;
    return false;
}

Json renamedPass(const Json& v, const std::string& from, const std::string& to) {
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        for (const char* output : {".color", ".depth", ".mesh"})
            if (s == from + output) return to + output;
        if (s.rfind("@" + from + ".", 0) == 0) return "@" + to + s.substr(from.size() + 1);
        return v;
    }
    Json out = v;
    if (v.is_array())
        for (size_t i = 0; i < v.size(); i++) out[i] = renamedPass(v[i], from, to);
    else if (v.is_object())
        for (auto it = v.begin(); it != v.end(); ++it) out[it.key()] = renamedPass(it.value(), from, to);
    return out;
}

const char* kMeshShader = R"slang(// @NAME@.slang: draws the pass's mesh, lit, with a texture. gpuspy reloads the
// project when this file is saved.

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

const char* kImageShader = R"slang(// @NAME@.slang: draws over the whole picture, from the picture of an earlier
// pass. Its mesh is "fullscreen". gpuspy reloads the project when this file is
// saved.

// What it reads. The project file names the pass: "<pass>.color", or
// "<pass>.depth" for its depth.
Sampler2D source;

struct Params
{
    float2 resolution; // "@resolution": the width and height of this picture
};
ConstantBuffer<Params> params;

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(float3 position : POSITION, float2 uv : TEXCOORD0)
{
    VertexOutput output;
    output.clipPosition = float4(position, 1.0);
    output.uv = uv;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float4 colour = source.Sample(input.uv);

    // WATCH shows a value as a picture with its min, max and mean.
    float brightness = dot(colour.rgb, float3(0.2126, 0.7152, 0.0722));
    WATCH(brightness);

    return colour;
}
)slang";

} // namespace

// "Sampler2D<vector<float,4>>" as a shader writes it: "Sampler2D<float4>".
std::string shortType(std::string type) {
    for (size_t at; (at = type.find("vector<")) != std::string::npos;) {
        const size_t comma = type.find(',', at), close = type.find('>', at);
        if (comma == std::string::npos || close == std::string::npos || comma > close) break;
        type.replace(at, close + 1 - at, type.substr(at + 7, comma - at - 7) + type.substr(comma + 1, close - comma - 1));
    }
    return type;
}

std::vector<InputSlot> inputSlots(const ShaderProgram& program) {
    std::vector<InputSlot> out;
    for (auto& p : program.params) {
        InputSlot slot;
        slot.path = p.name;
        slot.type = shortType(p.typeName);
        switch (p.kind) {
        case ParamKind::UniformBuffer:
        case ParamKind::PushConstants:
            for (auto& f : p.fields) {
                InputSlot field;
                field.kind = InputSlot::Numbers;
                field.path = f.path;
                field.type = f.typeName();
                field.field = f;
                out.push_back(field);
            }
            continue;
        case ParamKind::Texture:
        case ParamKind::CombinedTexture: slot.kind = InputSlot::Texture; break;
        case ParamKind::Sampler: slot.kind = InputSlot::Sampler; break;
        case ParamKind::StorageImage: slot.kind = InputSlot::Output; break;
        case ParamKind::Rays: slot.kind = InputSlot::Rays; break;
        case ParamKind::Buffer: slot.kind = InputSlot::Buffer; break;
        default: continue;
        }
        out.push_back(slot);
    }
    return out;
}

ProjectFiles listProjectFiles(const std::string& directory) {
    namespace fs = std::filesystem;
    ProjectFiles out;
    std::error_code error;
    fs::recursive_directory_iterator it(directory, fs::directory_options::skip_permission_denied, error), end;
    for (; !error && it != end; it.increment(error)) {
        const fs::path& path = it->path();
        const std::string name = path.filename().string();
        if (it->is_directory(error)) {
            if (name.empty() || name[0] == '.' || name == "gpuspy-out" || name == "build" || it.depth() >= 2)
                it.disable_recursion_pending();
            continue;
        }
        const std::string relative = fs::relative(path, directory, error).generic_string();
        if (error || relative.empty()) continue;
        const std::string extension = lower(path.extension().string());
        if (extension == ".slang") out.shaders.push_back(relative);
        else if (isMeshFile(relative)) out.meshes.push_back(relative);
        else if (oneOf(extension, {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".hdr", ".psd", ".gif"}))
            out.images.push_back(relative);
    }
    for (auto* list : {&out.shaders, &out.meshes, &out.images}) std::sort(list->begin(), list->end());
    return out;
}

std::vector<InputChoice> choicesFor(const InputSlot& slot, const std::vector<PassSummary>& passes, size_t index,
                                    const ProjectFiles& files) {
    std::vector<InputChoice> out;
    const char* computed = "Computed every frame";
    auto add = [&](std::string label, Json value, std::string note, std::string group, std::string kind = {}) {
        out.push_back({std::move(label), std::move(value), std::move(note), std::move(group), std::move(kind)});
    };
    const bool grid = index < passes.size() && passes[index].grid;

    switch (slot.kind) {
    case InputSlot::Numbers: {
        const UniformField& f = slot.field;
        const uint32_t n = f.componentCount();
        const bool isFloat = f.scalar == ScalarKind::Float;
        const bool matrix = isFloat && f.rows == 4 && f.cols == 4 && f.count == 1;
        add("not set", nullptr, "stays zero", "");
        if (matrix) {
            add("@model", "@model", "where the model puts the mesh", computed);
            add("@view", "@view", "the camera", computed);
            add("@proj", "@proj", "the camera's lens", computed);
            add("@viewProj", "@viewProj", "the camera and its lens", computed);
            add("@modelViewProj", "@modelViewProj", "model, camera and lens", computed);
            add("@invViewProj", "@invViewProj", "from the picture back to the world", computed);
            for (size_t i = 0; i < passes.size(); i++) {
                if (i == index || passes[i].grid) continue;
                const std::string at = "@" + passes[i].name;
                add(at + ".view", at + ".view", "the camera of " + passes[i].name, "Other passes");
                add(at + ".proj", at + ".proj", "the lens of " + passes[i].name, "Other passes");
                add(at + ".viewProj", at + ".viewProj", "the camera and lens of " + passes[i].name, "Other passes");
                add(at + ".invViewProj", at + ".invViewProj", "back to the world from " + passes[i].name,
                    "Other passes");
            }
        } else if (n == 1) {
            if (isFloat) {
                add("@time", "@time", "seconds since the start", computed);
                add("@deltaTime", "@deltaTime", "seconds since the frame before", computed);
            }
            add("@frame", "@frame", "the frame's number", computed);
            if (f.scalar == ScalarKind::Uint) add("@meshletCount", "@meshletCount", "how many meshlets the mesh has", computed);
            if (isFloat) add("formula", "=sin(time * 2)", "worked out every frame", computed, "formula");
        } else if (isFloat && n == 2 && f.count == 1) {
            add("@resolution", "@resolution", "width and height of the picture", computed);
            for (size_t i = 0; i < passes.size(); i++)
                if (i != index)
                    add("@" + passes[i].name + ".resolution", "@" + passes[i].name + ".resolution",
                        "the picture of " + passes[i].name, "Other passes");
        } else if (isFloat && n == 3 && f.count == 1) {
            add("@cameraPosition", "@cameraPosition", "where the camera is", computed);
            for (size_t i = 0; i < passes.size(); i++)
                if (i != index && !passes[i].grid)
                    add("@" + passes[i].name + ".cameraPosition", "@" + passes[i].name + ".cameraPosition",
                        "where the camera of " + passes[i].name + " is", "Other passes");
        }
        Json numbers = Json::array();
        for (uint32_t i = 0; i < n; i++) {
            const bool one = matrix && i % 5 == 0; // the identity
            if (f.scalar == ScalarKind::Bool) numbers.push_back(false);
            else if (isFloat) numbers.push_back(one ? 1.0 : 0.0);
            else numbers.push_back(0);
        }
        add(n == 1 ? "number" : "numbers", n == 1 ? numbers[0] : numbers, "the same every frame", "Values",
            "numbers");
        if (isFloat && f.count == 1 && f.rows == 1 && (n == 3 || n == 4))
            add("colour", "#ffffff", "picked as #rrggbb", "Values", "colour");
        break;
    }
    case InputSlot::Texture:
        add("not set", nullptr, "white", "");
        for (size_t i = 0; i < std::min(index, passes.size()); i++) {
            add(passes[i].name + ".color", passes[i].name + ".color", "the picture of " + passes[i].name,
                "Earlier passes");
            if (!passes[i].grid)
                add(passes[i].name + ".depth", passes[i].name + ".depth", "the depth of " + passes[i].name,
                    "Earlier passes");
        }
        for (const char* name : {"white", "black", "checker", "uv"})
            add(name, name, "", "Built in");
        add("colour", "#808080", "one colour", "Built in", "colour");
        add("gradient", Json{{"gradient", Json::array({"#000000", "#ffffff"})}}, "from left to right", "Built in",
            "gradient");
        for (auto& image : files.images) add(image, image, "", "Files in the project's folder");
        break;
    case InputSlot::Sampler:
        add("not set", nullptr, "repeats", "");
        add("repeat", "repeat", "outside 0..1 the texture repeats", "Values");
        add("clamp", "clamp", "outside 0..1 the edge goes on", "Values");
        break;
    case InputSlot::Rays:
        add("not set", nullptr, grid ? "(needs meshes)" : "the pass's own mesh", "");
        if (!grid) add("@mesh", "@mesh", "the pass's own mesh", "Meshes");
        for (size_t i = 0; i < passes.size(); i++)
            if (i != index && !passes[i].grid)
                add(passes[i].name + ".mesh", passes[i].name + ".mesh", "the mesh of " + passes[i].name, "Meshes");
        for (const char* shape : {"sphere", "cube", "plane"})
            add(std::string("a ") + shape, Json::array({Json{{"mesh", shape}}}), "a mesh of its own", "Meshes");
        break;
    case InputSlot::Buffer:
        add("not set", nullptr, "one element of zeros", "");
        break;
    case InputSlot::Output:
        break;
    }
    return out;
}

int choiceOf(const std::vector<InputChoice>& choices, const Json& current) {
    for (size_t i = 0; i < choices.size(); i++)
        if (choices[i].value == current) return (int)i;
    std::string kind;
    if (current.is_string()) {
        const std::string& s = current.get_ref<const std::string&>();
        kind = s.rfind('#', 0) == 0 ? "colour" : s.rfind('=', 0) == 0 ? "formula" : "";
    } else if (current.is_number() || current.is_boolean()) {
        kind = "numbers";
    } else if (current.is_array()) {
        kind = "numbers";
        for (auto& item : current)
            if (!item.is_number() && !item.is_boolean() && !(item.is_string() && item.get<std::string>().rfind('=', 0) == 0))
                kind.clear();
    } else if (current.is_object() && current.contains("gradient")) {
        kind = "gradient";
    } else if (current.is_object() && current.contains("texture")) {
        return choiceOf(choices, current["texture"]);
    }
    if (kind.empty()) return -1;
    for (size_t i = 0; i < choices.size(); i++)
        if (choices[i].kind == kind) return (int)i;
    return -1;
}

Json guessInput(const InputSlot& slot, const std::vector<PassSummary>& passes, size_t index) {
    const std::string name = baseName(slot.path);
    const std::string whole = lower(slot.path);
    const bool grid = index < passes.size() && passes[index].grid;
    switch (slot.kind) {
    case InputSlot::Numbers: {
        const UniformField& f = slot.field;
        const uint32_t n = f.componentCount();
        const bool isFloat = f.scalar == ScalarKind::Float;
        if (isFloat && f.rows == 4 && f.cols == 4 && f.count == 1) {
            if (contains(name, "invviewproj") || contains(name, "inverseviewproj")) return "@invViewProj";
            if (contains(name, "modelviewproj") || contains(name, "worldviewproj") || name == "mvp" || name == "wvp")
                return "@modelViewProj";
            if (contains(name, "viewproj") || name == "vp") return "@viewProj";
            if (contains(name, "proj")) return "@proj";
            if (contains(name, "view")) return "@view";
            if (contains(name, "model") || contains(name, "world") || contains(name, "object")) return "@model";
            return nullptr;
        }
        if (n == 1) {
            if (isFloat && oneOf(name, {"time", "seconds", "elapsed", "elapsedtime", "totaltime", "globaltime", "itime"}))
                return "@time";
            if (isFloat && oneOf(name, {"deltatime", "dt", "delta", "frametime", "timedelta"})) return "@deltaTime";
            if (oneOf(name, {"frame", "framenumber", "frameindex", "framecount", "iframe"})) return "@frame";
            if (f.scalar == ScalarKind::Uint && name == "meshletcount") return "@meshletCount";
            return nullptr;
        }
        if (!isFloat || f.count != 1 || f.rows != 1) return nullptr;
        if (n == 2 && oneOf(name, {"resolution", "screensize", "viewportsize", "iresolution", "rendersize",
                                    "targetsize", "screenresolution", "viewport"}))
            return "@resolution";
        if (n == 3 && (oneOf(name, {"cameraposition", "camerapos", "campos", "eye", "eyeposition", "eyepos",
                                     "viewpos", "viewposition", "camera"}) ||
                       (oneOf(name, {"position", "pos"}) && (contains(whole, "camera") || contains(whole, "eye")))))
            return "@cameraPosition";
        if ((n == 3 || n == 4) && looksLikeColour(name)) return "#ffffff";
        return nullptr;
    }
    case InputSlot::Texture: {
        // An earlier pass it is named after, the nearest first.
        for (size_t i = std::min(index, passes.size()); i-- > 0;) {
            if (!contains(name, lower(passes[i].name).c_str())) continue;
            return passes[i].name + (contains(name, "depth") && !passes[i].grid ? ".depth" : ".color");
        }
        if (index > 0 && index <= passes.size()) {
            const PassSummary& previous = passes[index - 1];
            if (contains(name, "depth") && !previous.grid) return previous.name + ".depth";
            if (oneOf(name, {"source", "src", "input", "previous", "prev", "image", "scene", "screen", "colour",
                             "color", "frame", "sourcecolor", "scenecolor", "inputtexture", "maintex"}))
                return previous.name + ".color";
        }
        for (const char* part : {"albedo", "diffuse", "basecolor", "base", "colormap", "colourmap", "maintex"})
            if (contains(name, part)) return "checker";
        return nullptr;
    }
    case InputSlot::Rays:
        if (grid) return Json::array({Json{{"mesh", "sphere"}}});
        return nullptr;
    default:
        return nullptr;
    }
}

std::string starterShader(const std::string& kind, const std::string& name) {
    std::string text = kind == "image" ? kImageShader : kMeshShader;
    for (size_t at; (at = text.find("@NAME@")) != std::string::npos;) text.replace(at, 6, name);
    return text;
}

JsonText ProjectEditor::read() const { return JsonText(readFile(file_)); }

JsonText::Path ProjectEditor::passPath(const JsonText& text, size_t index) {
    if (text.has({"passes"})) return {"passes", index};
    if (index != 0) throw std::runtime_error("the project has a single pass");
    return {};
}

void ProjectEditor::write(const std::string& text) {
    {
        std::ofstream out(file_, std::ios::binary | std::ios::trunc);
        out << text;
        out.close();
        if (!out) throw std::runtime_error("cannot write " + file_);
    }
    written_ = text;
}

void ProjectEditor::change(const std::string& what, const std::function<void(JsonText&)>& edit) {
    const std::string before = readFile(file_);
    if (!history_.empty() && before != written_) history_.clear(); // changed elsewhere since
    JsonText text(before);
    edit(text);
    if (text.text() == before) return;
    write(text.text());
    history_.push_back({what, before});
    if (history_.size() > 200) history_.erase(history_.begin());
    last_ = what;
}

bool ProjectEditor::undo() {
    if (history_.empty()) return false;
    if (readFile(file_) != written_) {
        history_.clear();
        return false;
    }
    write(history_.back().second);
    last_ = "undid: " + history_.back().first;
    history_.pop_back();
    return true;
}

void ProjectEditor::setInput(size_t pass, const std::string& input, const Json& value) {
    change("set " + input, [&](JsonText& text) {
        JsonText::Path path = passPath(text, pass);
        path.push_back("inputs");
        path.push_back(input);
        text.set(path, value);
    });
}

void ProjectEditor::clearInput(size_t pass, const std::string& input) {
    change("took out " + input, [&](JsonText& text) {
        JsonText::Path path = passPath(text, pass);
        path.push_back("inputs");
        path.push_back(input);
        if (text.has(path)) text.remove(path);
    });
}

void ProjectEditor::setPassValue(size_t pass, const std::string& key, const Json& value) {
    change("set " + key, [&](JsonText& text) {
        JsonText::Path path = passPath(text, pass);
        path.push_back(key);
        if (value.is_null()) {
            if (text.has(path)) text.remove(path);
        } else {
            text.set(path, value);
        }
    });
}

void ProjectEditor::setPlaced(size_t pass, const std::string& what, const std::string& key, const Json& value) {
    change("set " + what + " " + key, [&](JsonText& text) {
        JsonText::Path path = placedPath(text, pass, what);
        path.push_back(key);
        text.set(path, value);
    });
}

JsonText::Path ProjectEditor::placedPath(const JsonText& text, size_t pass, const std::string& what) {
    JsonText::Path own = passPath(text, pass);
    own.push_back(what);
    return !text.has(own) && text.has({"passes"}) && text.has({what}) ? JsonText::Path{what} : own;
}

namespace {

// The inputs of a pass that `program` has: those it does not are taken out
// (when `prune`), and those that are not set and have a good guess are set.
void fitInputs(JsonText& text, size_t pass, const ShaderProgram& program, const std::vector<PassSummary>& passes,
               bool prune) {
    JsonText::Path inputs = ProjectEditor::passPath(text, pass);
    inputs.push_back("inputs");
    const std::vector<InputSlot> slots = inputSlots(program);
    if (prune && text.has(inputs))
        for (auto& key : text.keys(inputs)) {
            bool known = false;
            for (auto& slot : slots) known = known || slot.path == key;
            JsonText::Path input = inputs;
            input.push_back(key);
            if (!known) text.remove(input);
        }
    for (auto& slot : slots) {
        JsonText::Path input = inputs;
        input.push_back(slot.path);
        if (text.has(input)) continue;
        const Json guess = guessInput(slot, passes, pass);
        if (!guess.is_null()) text.set(input, guess);
    }
}

} // namespace

void ProjectEditor::setShader(size_t pass, const std::string& shader, const ShaderProgram* program,
                              const std::vector<PassSummary>& passes, const Json& mesh) {
    change("set the shader " + shader, [&](JsonText& text) {
        JsonText::Path path = passPath(text, pass);
        path.push_back("shader");
        text.set(path, shader);
        if (!mesh.is_null()) {
            path.back() = "mesh";
            text.set(path, mesh);
        }
        if (program) fitInputs(text, pass, *program, passes, true);
    });
}

void ProjectEditor::fillInputs(size_t pass, const ShaderProgram& program, const std::vector<PassSummary>& passes) {
    change("filled in inputs by name", [&](JsonText& text) { fitInputs(text, pass, program, passes, false); });
}

void ProjectEditor::addPass(const Json& pass) {
    change("added the pass " + pass.value("name", std::string("?")), [&](JsonText& text) {
        if (!text.has({"passes"})) {
            // The shader and what belongs to it move into the first pass;
            // what is left at the top is what every pass starts from.
            text.set({"passes"}, Json::array());
            text.insert({"passes"}, 0, Json{{"name", "main"}});
            for (const char* key : {"shader", "vertex", "shape", "inputs"}) {
                if (!text.has({key})) continue;
                const std::string raw = text.raw({key});
                const size_t indent = text.indentAt({key});
                const std::string comment = text.commentAbove({key});
                text.remove({key}, true);
                text.setRaw({"passes", size_t{0}, key}, raw, indent, comment);
            }
        }
        text.insert({"passes"}, text.size({"passes"}), pass);
    });
}

void ProjectEditor::removePass(size_t pass) {
    change("removed a pass", [&](JsonText& text) {
        if (!text.has({"passes"}) || text.size({"passes"}) < 2)
            throw std::runtime_error("a project needs one pass; this is the last");
        const JsonText::Path path = passPath(text, pass);
        JsonText::Path namePath = path;
        namePath.push_back("name");
        const std::string name = text.has(namePath) ? text.value(namePath).get<std::string>()
                                                    : "pass" + std::to_string(pass + 1);
        for (size_t i = 0; i < text.size({"passes"}); i++) {
            if (i == pass) continue;
            const JsonText::Path inputs{"passes", i, "inputs"};
            if (!text.has(inputs)) continue;
            for (auto& key : text.keys(inputs)) {
                JsonText::Path input = inputs;
                input.push_back(key);
                if (readsPass(text.value(input), name)) text.remove(input);
            }
        }
        text.remove(path);
    });
}

void ProjectEditor::movePass(size_t pass, int by) {
    change("moved a pass", [&](JsonText& text) {
        if (!text.has({"passes"})) return;
        const long to = (long)pass + by;
        if (to < 0 || to >= (long)text.size({"passes"})) return;
        text.swap({"passes"}, pass, (size_t)to);
    });
}

void ProjectEditor::renamePass(size_t pass, const std::string& name) {
    bool plain = !name.empty();
    for (char c : name) plain = plain && (std::isalnum((unsigned char)c) || c == '_' || c == '-');
    if (!plain) throw std::runtime_error("a pass's name may only have letters, digits, _ and -");
    change("renamed a pass to " + name, [&](JsonText& text) {
        if (!text.has({"passes"})) throw std::runtime_error("a project with one shader has no pass names");
        const size_t count = text.size({"passes"});
        auto nameOf = [&](size_t i) {
            const JsonText::Path at{"passes", i, "name"};
            return text.has(at) ? text.value(at).get<std::string>() : "pass" + std::to_string(i + 1);
        };
        const std::string old = nameOf(pass);
        if (old == name) return;
        for (size_t i = 0; i < count; i++)
            if (i != pass && nameOf(i) == name) throw std::runtime_error("there is already a pass called " + name);
        text.set({"passes", pass, "name"}, name);
        for (size_t i = 0; i < count; i++) {
            const JsonText::Path inputs{"passes", i, "inputs"};
            if (!text.has(inputs)) continue;
            for (auto& key : text.keys(inputs)) {
                JsonText::Path input = inputs;
                input.push_back(key);
                const Json was = text.value(input);
                const Json now = renamedPass(was, old, name);
                if (now != was) text.set(input, now);
            }
        }
    });
}

} // namespace gpuspy
