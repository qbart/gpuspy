#include "shader.h"

#include "platform.h"

#include <slang.h>
#include <slang-com-ptr.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

using Slang::ComPtr;

namespace gpuspy {

const char* stageName(Stage stage) {
    switch (stage) {
    case Stage::Vertex: return "vertex";
    case Stage::Hull: return "hull";
    case Stage::Domain: return "domain";
    case Stage::Geometry: return "geometry";
    case Stage::Task: return "task";
    case Stage::Mesh: return "mesh";
    case Stage::Fragment: return "fragment";
    case Stage::Compute: return "compute";
    case Stage::RayGeneration: return "ray generation";
    case Stage::Miss: return "miss";
    case Stage::ClosestHit: return "closest hit";
    case Stage::AnyHit: return "any hit";
    default: return "none";
    }
}


uint32_t ShaderParam::elementComponents() const {
    uint32_t total = 0;
    for (auto& field : elementFields) total += field.componentCount();
    return total;
}

std::string UniformField::typeName() const {
    const char* base = scalar == ScalarKind::Float ? "float"
                     : scalar == ScalarKind::Int   ? "int"
                     : scalar == ScalarKind::Uint  ? "uint"
                                                   : "bool";
    std::string s = base;
    if (rows > 1) s += std::to_string(rows) + "x" + std::to_string(cols);
    else if (cols > 1) s += std::to_string(cols);
    if (count > 1) s += "[" + std::to_string(count) + "]";
    return s;
}

const ShaderParam* ShaderProgram::findParam(const std::string& name) const {
    for (auto& p : params)
        if (p.name == name) return &p;
    return nullptr;
}

struct Compiler::Impl {
    ComPtr<slang::IGlobalSession> global;
};

std::string slangVersion() {
    const char* tag = spGetBuildTagString();
    return tag && *tag ? tag : "of an unknown version";
}

Compiler::Compiler() : impl_(new Impl) {
    if (SLANG_FAILED(slang::createGlobalSession(impl_->global.writeRef()))) {
        delete impl_;
        throw CompileError("could not start the Slang compiler");
    }
}

Compiler::~Compiler() { delete impl_; }

namespace {

std::string blobText(slang::IBlob* blob) {
    if (!blob) return {};
    return std::string((const char*)blob->getBufferPointer(), blob->getBufferSize());
}

// One front-to-back build of the shader with a given set of preprocessor macros.
struct Build {
    ComPtr<slang::ISession> session;
    ComPtr<slang::IComponentType> program;
    slang::IModule* module = nullptr;
    slang::ProgramLayout* layout = nullptr;
    int vertexIndex = -1;
    int hullIndex = -1, domainIndex = -1; // both or neither
    int geometryIndex = -1;
    int taskIndex = -1, meshIndex = -1; // a mesh shader in place of all the above
    int fragmentIndex = -1;
    int computeIndex = -1; // set, and the others not, for a compute shader
    // Shaders that trace rays, also instead of the others: every entry point
    // of theirs, with its stage.
    std::vector<std::pair<int, Stage>> rays;
    int indexOf(Stage stage) const {
        return stage == Stage::Vertex ? vertexIndex : stage == Stage::Hull ? hullIndex
             : stage == Stage::Domain ? domainIndex : stage == Stage::Geometry ? geometryIndex
             : stage == Stage::Task ? taskIndex : stage == Stage::Mesh ? meshIndex
             : stage == Stage::Fragment ? fragmentIndex : computeIndex;
    }
    std::string nameOf(Stage stage) const {
        const char* name = layout->getEntryPointByIndex(indexOf(stage))->getName();
        return name ? name : "";
    }
    std::string diagnostics;
};

// The entry points used are the first of each stage, among all of the file or
// among those named in `only`. A file with a compute entry point and no
// vertex or fragment one is a compute shader.
Build build(slang::IGlobalSession* global, const std::string& path, const std::string& source,
            const CompileOptions& options,
            const std::vector<std::pair<std::string, std::string>>& macros,
            const std::vector<std::string>& only = {}) {
    Build b;

    slang::TargetDesc target;
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("spirv_1_5");

    std::vector<std::string> paths;
    paths.push_back(std::filesystem::path(path).parent_path().string());
    for (auto& p : options.searchPaths) paths.push_back(p);
    paths.push_back(shaderDirectory());
    std::vector<const char*> pathPtrs;
    for (auto& p : paths) pathPtrs.push_back(p.c_str());

    std::vector<slang::PreprocessorMacroDesc> macroDescs;
    for (auto& m : macros) macroDescs.push_back({m.first.c_str(), m.second.c_str()});

    slang::SessionDesc desc;
    desc.targets = &target;
    desc.targetCount = 1;
    desc.searchPaths = pathPtrs.data();
    desc.searchPathCount = (SlangInt)pathPtrs.size();
    desc.preprocessorMacros = macroDescs.data();
    desc.preprocessorMacroCount = (SlangInt)macroDescs.size();
    desc.defaultMatrixLayoutMode =
        options.columnMajor ? SLANG_MATRIX_LAYOUT_COLUMN_MAJOR : SLANG_MATRIX_LAYOUT_ROW_MAJOR;
    // A shader that uses what is beyond plain SPIR-V 1.5 (ray queries, mesh
    // shaders) gets it, and Slang warns that it did (41012). Whether the
    // device can run it is checked when the pass is set up.
    slang::CompilerOptionEntry quiet;
    quiet.name = slang::CompilerOptionName::DisableWarning;
    quiet.value.kind = slang::CompilerOptionValueKind::String;
    quiet.value.stringValue0 = "41012";
    desc.compilerOptionEntries = &quiet;
    desc.compilerOptionEntryCount = 1;
    if (SLANG_FAILED(global->createSession(desc, b.session.writeRef())))
        throw CompileError("could not create a Slang session");

    ComPtr<slang::IBlob> diag;
    std::string moduleName = std::filesystem::path(path).stem().string();
    b.module = b.session->loadModuleFromSourceString(moduleName.c_str(), path.c_str(),
                                                     source.c_str(), diag.writeRef());
    b.diagnostics += blobText(diag);
    if (!b.module) throw CompileError(b.diagnostics.empty() ? "compile failed" : b.diagnostics);

    std::vector<ComPtr<slang::IEntryPoint>> entries;
    std::vector<slang::IComponentType*> parts{b.module};
    if (only.empty()) {
        for (SlangInt32 i = 0; i < b.module->getDefinedEntryPointCount(); i++) {
            ComPtr<slang::IEntryPoint> ep;
            b.module->getDefinedEntryPoint(i, ep.writeRef());
            entries.push_back(ep);
            parts.push_back(ep.get());
        }
    } else {
        // Only those named: an entry point that another one calls cannot be
        // an entry point of the same program.
        for (const std::string& name : only) {
            ComPtr<slang::IEntryPoint> ep;
            if (SLANG_FAILED(b.module->findEntryPointByName(name.c_str(), ep.writeRef())) || !ep)
                throw CompileError(path + ": no entry point named " + name);
            entries.push_back(ep);
            parts.push_back(ep.get());
        }
    }

    ComPtr<slang::IComponentType> composed;
    diag = nullptr;
    SlangResult r = b.session->createCompositeComponentType(parts.data(), (SlangInt)parts.size(),
                                                            composed.writeRef(), diag.writeRef());
    b.diagnostics += blobText(diag);
    if (SLANG_FAILED(r)) throw CompileError(b.diagnostics);

    diag = nullptr;
    r = composed->link(b.program.writeRef(), diag.writeRef());
    b.diagnostics += blobText(diag);
    if (SLANG_FAILED(r)) throw CompileError(b.diagnostics);

    diag = nullptr;
    b.layout = b.program->getLayout(0, diag.writeRef());
    b.diagnostics += blobText(diag);
    if (!b.layout) throw CompileError(b.diagnostics);

    for (SlangUInt i = 0; i < b.layout->getEntryPointCount(); i++) {
        auto* entry = b.layout->getEntryPointByIndex(i);
        const SlangStage stage = entry->getStage();
        auto first = [&](int& index) {
            if (index < 0) index = (int)i;
        };
        if (stage == SLANG_STAGE_VERTEX) first(b.vertexIndex);
        if (stage == SLANG_STAGE_HULL) first(b.hullIndex);
        if (stage == SLANG_STAGE_DOMAIN) first(b.domainIndex);
        if (stage == SLANG_STAGE_GEOMETRY) first(b.geometryIndex);
        if (stage == SLANG_STAGE_AMPLIFICATION) first(b.taskIndex);
        if (stage == SLANG_STAGE_MESH) first(b.meshIndex);
        if (stage == SLANG_STAGE_FRAGMENT) first(b.fragmentIndex);
        if (stage == SLANG_STAGE_COMPUTE) first(b.computeIndex);
        if (stage == SLANG_STAGE_RAY_GENERATION) b.rays.push_back({(int)i, Stage::RayGeneration});
        if (stage == SLANG_STAGE_MISS) b.rays.push_back({(int)i, Stage::Miss});
        if (stage == SLANG_STAGE_CLOSEST_HIT) b.rays.push_back({(int)i, Stage::ClosestHit});
        if (stage == SLANG_STAGE_ANY_HIT) b.rays.push_back({(int)i, Stage::AnyHit});
        if (stage == SLANG_STAGE_INTERSECTION || stage == SLANG_STAGE_CALLABLE)
            throw CompileError(path + ": '" + (entry->getName() ? entry->getName() : "") + "' is " +
                               (stage == SLANG_STAGE_INTERSECTION ? "an intersection" : "a callable") +
                               " shader, which gpuspy cannot run yet; of the shaders that trace rays it runs "
                               "ray generation, miss, closest hit and any hit ones");
    }
    const bool draws = b.vertexIndex >= 0 || b.fragmentIndex >= 0 || b.hullIndex >= 0 || b.domainIndex >= 0 ||
                       b.geometryIndex >= 0 || b.meshIndex >= 0 || b.taskIndex >= 0;
    if (!b.rays.empty()) {
        if (draws || b.computeIndex >= 0)
            throw CompileError(path + ": has shaders that trace rays (ray generation, miss, hit) next to an entry "
                                      "point of another stage; a pass runs the one or the other, so give them a "
                                      "file and a pass of their own");
        size_t generators = 0, misses = 0;
        for (auto& ray : b.rays) {
            generators += ray.second == Stage::RayGeneration;
            misses += ray.second == Stage::Miss;
        }
        if (generators != 1)
            throw CompileError(path + ": has " + (generators ? "more than one" : "no") +
                               " [shader(\"raygeneration\")] entry point; a pass starts its rays from one");
        if (misses == 0)
            throw CompileError(path + ": needs a [shader(\"miss\")] entry point, for the rays that hit nothing");
        return b;
    }
    if (b.computeIndex >= 0 && draws)
        throw CompileError(path + ": has a [shader(\"compute\")] entry point next to one of another stage; "
                                  "a pass runs either a compute shader or a vertex and a fragment "
                                  "shader, so give the compute shader a file and a pass of its own");
    if (b.meshIndex >= 0 && (b.vertexIndex >= 0 || b.hullIndex >= 0 || b.domainIndex >= 0 || b.geometryIndex >= 0))
        throw CompileError(path + ": has a [shader(\"mesh\")] entry point next to a vertex, hull, domain or "
                                  "geometry one; a mesh shader stands in for all of those");
    if (b.taskIndex >= 0 && b.meshIndex < 0)
        throw CompileError(path + ": has a [shader(\"amplification\")] entry point (a task shader) and no "
                                  "[shader(\"mesh\")] one for it to start");
    if (b.computeIndex < 0 && ((b.vertexIndex < 0 && b.meshIndex < 0) || b.fragmentIndex < 0))
        throw CompileError(path + ": needs one [shader(\"vertex\")] and one [shader(\"fragment\")] "
                                  "entry point (or a [shader(\"mesh\")] one in place of the vertex shader), "
                                  "or one [shader(\"compute\")]");
    if ((b.hullIndex < 0) != (b.domainIndex < 0))
        throw CompileError(path + ": has a [shader(\"" + (b.hullIndex < 0 ? "domain" : "hull") +
                           "\")] entry point and no [shader(\"" + (b.hullIndex < 0 ? "hull" : "domain") +
                           "\")] one; tessellation takes both");
    return b;
}

ScalarKind scalarKind(slang::TypeReflection::ScalarType t, const std::string& where) {
    switch (t) {
    case slang::TypeReflection::Float32: return ScalarKind::Float;
    case slang::TypeReflection::Int32: return ScalarKind::Int;
    case slang::TypeReflection::UInt32: return ScalarKind::Uint;
    case slang::TypeReflection::Bool: return ScalarKind::Bool;
    default: throw CompileError(where + ": only 32-bit float, int, uint and bool are supported");
    }
}

// Flattens a struct inside a uniform buffer into its scalar/vector/matrix leaves.
void collectFields(slang::TypeLayoutReflection* type, const std::string& path, uint32_t offset,
                   bool std430, bool columnMajor, std::vector<UniformField>& out) {
    using Kind = slang::TypeReflection::Kind;
    Kind kind = type->getKind();

    uint32_t count = 1, stride = 0;
    slang::TypeLayoutReflection* leaf = type;
    if (kind == Kind::Array) {
        count = (uint32_t)type->getElementCount();
        stride = (uint32_t)type->getElementStride(SLANG_PARAMETER_CATEGORY_UNIFORM);
        leaf = type->getElementTypeLayout();
        kind = leaf->getKind();
        if (kind == Kind::Struct || kind == Kind::Array) {
            for (uint32_t i = 0; i < count; i++)
                collectFields(leaf, path + "[" + std::to_string(i) + "]", offset + i * stride,
                              std430, columnMajor, out);
            return;
        }
    }

    if (kind == Kind::Struct) {
        for (unsigned i = 0; i < leaf->getFieldCount(); i++) {
            auto* field = leaf->getFieldByIndex(i);
            std::string name = path.empty() ? field->getName() : path + "." + field->getName();
            collectFields(field->getTypeLayout(), name,
                          offset + (uint32_t)field->getOffset(slang::ParameterCategory::Uniform),
                          std430, columnMajor, out);
        }
        return;
    }

    UniformField f;
    f.path = path;
    f.offset = offset;
    f.count = count;
    f.stride = stride;
    if (kind == Kind::Scalar) {
        f.scalar = scalarKind(leaf->getScalarType(), path);
    } else if (kind == Kind::Vector) {
        f.scalar = scalarKind(leaf->getType()->getElementType()->getScalarType(), path);
        f.cols = (uint32_t)leaf->getType()->getElementCount();
    } else if (kind == Kind::Matrix) {
        f.scalar = scalarKind(leaf->getType()->getElementType()->getScalarType(), path);
        f.rows = leaf->getRowCount();
        f.cols = leaf->getColumnCount();
        // Each row (or column, when column-major) is laid out like a vector.
        uint32_t minor = columnMajor ? f.rows : f.cols;
        f.matrixStride = (minor == 2 && std430) ? 8 : 16;
    } else {
        throw CompileError(path + ": this type is not supported inside a uniform buffer");
    }
    out.push_back(f);
}

void collectVertexInputs(slang::VariableLayoutReflection* var, uint32_t base,
                         std::vector<VertexInput>& out) {
    using Kind = slang::TypeReflection::Kind;
    auto* type = var->getTypeLayout();
    if (type->getSize(slang::ParameterCategory::VaryingInput) == 0) return; // system value
    uint32_t location = base + (uint32_t)var->getOffset(slang::ParameterCategory::VaryingInput);

    if (type->getKind() == Kind::Struct) {
        for (unsigned i = 0; i < type->getFieldCount(); i++)
            collectVertexInputs(type->getFieldByIndex(i), location, out);
        return;
    }

    VertexInput in;
    in.name = var->getName() ? var->getName() : "";
    if (const char* s = var->getSemanticName()) {
        in.semantic = s;
        in.semanticIndex = (uint32_t)var->getSemanticIndex();
    }
    in.location = location;
    if (type->getKind() == Kind::Scalar) {
        in.scalar = scalarKind(type->getScalarType(), in.name);
    } else if (type->getKind() == Kind::Vector) {
        in.scalar = scalarKind(type->getType()->getElementType()->getScalarType(), in.name);
        in.components = (uint32_t)type->getType()->getElementCount();
    } else {
        throw CompileError("vertex input '" + in.name + "': only scalars and vectors are supported");
    }
    out.push_back(in);
}

// ---- Watches in the vertex stage -------------------------------------------
//
// A vertex shader cannot write to the watch images at a pixel, so what it
// watches is handed to the fragment stage as extra outputs. The shader's own
// entry points cannot be given more outputs from inside, so gpuspy writes an
// entry point around each: the vertex one adds the outputs, the fragment one
// writes what arrives to the watch images and then runs the shader's own.

// Whether a SPIR-V module declares a capability.
bool hasCapability(const std::vector<uint32_t>& code, uint32_t capability) {
    const uint32_t opCapability = 17;
    for (size_t i = 5; i < code.size();) {
        const uint32_t op = code[i] & 0xffff, words = code[i] >> 16;
        if (words == 0 || i + words > code.size()) break;
        if (op == opCapability && words == 2 && code[i + 1] == capability) return true;
        i += words;
    }
    return false;
}

// The 32-bit constants of a SPIR-V module.
std::vector<uint32_t> constantsOf(const std::vector<uint32_t>& code) {
    const uint32_t opConstant = 43;
    std::vector<uint32_t> out;
    for (size_t i = 5; i < code.size();) {
        const uint32_t op = code[i] & 0xffff, words = code[i] >> 16;
        if (words == 0 || i + words > code.size()) break;
        if (op == opConstant && words == 4) out.push_back(code[i + 3]);
        i += words;
    }
    return out;
}

std::string fullName(slang::TypeReflection* type) {
    ComPtr<slang::IBlob> name;
    if (!type || SLANG_FAILED(type->getFullName(name.writeRef()))) return {};
    return blobText(name);
}

// An entry point as it has to be written again to call it: its parameters
// as declarations and as arguments.
struct Signature {
    std::string name;
    std::string parameters; // "VertexInput input, uint id : SV_VERTEXID"
    std::string arguments;  // "input, id"
    std::string result;     // "VertexOutput", or "void"
    std::string semantic;   // of the result, with " : " in front; empty if none
    // Where SV_Position is once the function has been called with its result
    // in `gpuspy_result`: "gpuspy_result.position". Empty if it was not found.
    std::string position;
};

std::string semanticOf(slang::VariableLayoutReflection* var) {
    const char* name = var ? var->getSemanticName() : nullptr;
    if (!name || !*name) return {};
    const size_t index = var->getSemanticIndex();
    return std::string(" : ") + name + (index ? std::to_string(index) : "");
}

// The part of an output that is SV_Position, written as it is reached from
// `path`; empty if there is none in it.
std::string positionIn(slang::VariableLayoutReflection* var, const std::string& path) {
    if (!var) return {};
    std::string semantic = var->getSemanticName() ? var->getSemanticName() : "";
    for (char& c : semantic) c = (char)toupper((unsigned char)c);
    if (semantic == "SV_POSITION") return path;
    auto* type = var->getTypeLayout();
    if (!type || type->getKind() != slang::TypeReflection::Kind::Struct) return {};
    for (unsigned i = 0; i < type->getFieldCount(); i++) {
        auto* field = type->getFieldByIndex(i);
        if (!field->getName()) continue;
        const std::string found = positionIn(field, path + "." + field->getName());
        if (!found.empty()) return found;
    }
    return {};
}

// The same among the fields of what a stream or a mesh shader's vertices are
// made of, written as it is reached from one of them: "position".
std::string positionAmong(slang::TypeLayoutReflection* element) {
    if (!element || element->getKind() != slang::TypeReflection::Kind::Struct) return {};
    for (unsigned i = 0; i < element->getFieldCount(); i++) {
        auto* field = element->getFieldByIndex(i);
        if (!field->getName()) continue;
        const std::string found = positionIn(field, field->getName());
        if (!found.empty()) return found;
    }
    return {};
}

Signature signatureOf(slang::EntryPointReflection* entry, const std::string& path) {
    auto* function = entry->getFunction();
    Signature out;
    out.name = entry->getName() ? entry->getName() : "";
    auto fail = [&](const std::string& what) {
        return CompileError(path + ": a watch before the fragment shader needs gpuspy to call '" + out.name +
                            "' from an entry point of its own, and it cannot write that: " + what);
    };
    if (!function || out.name.empty()) throw fail("the entry point cannot be looked at");
    out.result = fullName(function->getReturnType());
    if (out.result.empty()) throw fail("its result has no type name");
    out.semantic = semanticOf(entry->getResultVarLayout());
    out.position = positionIn(entry->getResultVarLayout(), "gpuspy_result");
    for (unsigned i = 0; i < entry->getParameterCount(); i++) {
        auto* layout = entry->getParameterByIndex(i);
        auto* variable = layout->getVariable();
        const std::string name = variable && variable->getName() ? variable->getName() : "";
        const std::string type = variable ? fullName(variable->getType()) : "";
        if (name.empty() || type.empty()) throw fail("parameter " + std::to_string(i + 1) + " has no name or type");
        const char* direction = variable->findModifier(slang::Modifier::InOut) ? "inout "
                              : variable->findModifier(slang::Modifier::Out)   ? "out "
                                                                               : "";
        out.parameters += direction + type + " " + name + semanticOf(layout) + ", ";
        if (*direction && out.position.empty()) out.position = positionIn(layout, name);
        out.arguments += std::string(i ? ", " : "") + name;
    }
    return out;
}

// The locations an entry point's varyings of one direction occupy, sorted.
// Parameters gpuspy added itself are left out.
void collectLocations(slang::VariableLayoutReflection* var, uint32_t base, slang::ParameterCategory category,
                      std::vector<uint32_t>& out) {
    if (!var) return;
    auto* type = var->getTypeLayout();
    const uint32_t size = (uint32_t)type->getSize(category);
    if (size == 0) return;
    const uint32_t location = base + (uint32_t)var->getOffset(category);
    // What a geometry shader appends to its stream. Of a stream gpuspy made
    // carry watches, only the shader's own part counts.
    if (type->getKind() == slang::TypeReflection::Kind::OutputStream) {
        auto* element = type->getElementTypeLayout();
        if (element && element->getKind() == slang::TypeReflection::Kind::Struct) {
            for (unsigned i = 0; i < element->getFieldCount(); i++) {
                auto* field = element->getFieldByIndex(i);
                if (field->getName() && !strcmp(field->getName(), "gpuspy_spy")) continue;
                collectLocations(field, location, category, out);
            }
            return;
        }
    }
    if (type->getKind() == slang::TypeReflection::Kind::Struct) {
        for (unsigned i = 0; i < type->getFieldCount(); i++)
            collectLocations(type->getFieldByIndex(i), location, category, out);
        return;
    }
    for (uint32_t i = 0; i < size; i++) out.push_back(location + i);
}

std::vector<uint32_t> locationsOf(slang::EntryPointReflection* entry, slang::ParameterCategory category) {
    std::vector<uint32_t> out;
    for (unsigned i = 0; i < entry->getParameterCount(); i++) {
        auto* parameter = entry->getParameterByIndex(i);
        const char* name = parameter->getName();
        if (name && (!strcmp(name, "gpuspy_out") || !strcmp(name, "gpuspy_in"))) continue;
        collectLocations(parameter, 0, category, out);
    }
    collectLocations(entry->getResultVarLayout(), 0, category, out);
    std::sort(out.begin(), out.end());
    return out;
}

// What ties the stages together and to the mesh and the targets: the inputs
// of the vertex shader, the outputs of the carrier (the stage the fragment
// shader gets its inputs from), and the fragment shader's inputs and outputs.
// The entry points gpuspy writes must leave all of it where the shader put it.
struct Interface {
    std::vector<uint32_t> vertexIn, carrierOut, fragmentIn, fragmentOut;
    bool operator==(const Interface& o) const {
        return vertexIn == o.vertexIn && carrierOut == o.carrierOut && fragmentIn == o.fragmentIn &&
               fragmentOut == o.fragmentOut;
    }
};

// "0 1 2", or "none".
std::string locationList(const std::vector<uint32_t>& locations) {
    std::string out;
    for (uint32_t location : locations) out += (out.empty() ? "" : " ") + std::to_string(location);
    return out.empty() ? "none" : out;
}

// What of `now` is not where `before` has it, for the message that says so:
// " The geometry shader's outputs were at locations 0 1 and are now at 0 2."
std::string movedIn(const Interface& before, const Interface& now, const std::string& carrier) {
    std::string out;
    auto compare = [&](const std::vector<uint32_t>& was, const std::vector<uint32_t>& is, const std::string& what) {
        if (was == is) return;
        out += " The " + what + " were at locations " + locationList(was) + " and are now at " + locationList(is) + ".";
    };
    compare(before.vertexIn, now.vertexIn, "vertex shader's inputs");
    compare(before.carrierOut, now.carrierOut, carrier + " shader's outputs");
    compare(before.fragmentIn, now.fragmentIn, "fragment shader's inputs");
    compare(before.fragmentOut, now.fragmentOut, "fragment shader's outputs");
    return out;
}

Interface interfaceOf(const Build& b) {
    using Category = slang::ParameterCategory;
    auto* carrier = b.layout->getEntryPointByIndex(b.meshIndex >= 0       ? b.meshIndex
                                                   : b.geometryIndex >= 0 ? b.geometryIndex
                                                   : b.domainIndex >= 0   ? b.domainIndex
                                                                          : b.vertexIndex);
    auto* fragment = b.layout->getEntryPointByIndex(b.fragmentIndex);
    Interface out;
    // A mesh shader takes nothing from the mesh by itself.
    if (b.vertexIndex >= 0) out.vertexIn = locationsOf(b.layout->getEntryPointByIndex(b.vertexIndex), Category::VaryingInput);
    out.carrierOut = locationsOf(carrier, Category::VaryingOutput);
    out.fragmentIn = locationsOf(fragment, Category::VaryingInput);
    out.fragmentOut = locationsOf(fragment, Category::VaryingOutput);
    return out;
}

const char* const kVertexWrapper = "gpuspyVertexMain";
const char* const kDomainWrapper = "gpuspyDomainMain";
const char* const kGeometryWrapper = "gpuspyGeometryMain";
const char* const kMeshWrapper = "gpuspyMeshMain";
const char* const kFragmentWrapper = "gpuspyFragmentMain";

const char* const kWrapperBanner =
    "\n// ---- added by gpuspy: takes what is watched before the fragment shader to the pixels ----\n";

// The entry point gpuspy puts around the carrier's, as source to put after
// the shader's: called `wrapper`, with `attributes` in front. `location` is
// the first location free in the carrier and the fragment shader.
std::string carrierWrapper(const Signature& vertex, const std::string& attributes, const char* wrapper,
                           uint32_t location) {
    const std::string at = "[[vk::location(" + std::to_string(location) + ")]] ";
    const bool vertexVoid = vertex.result == "void";
    // The shader's own outputs come first, so that they keep their locations.
    std::string out = attributes + "\nvoid " + wrapper + "(" + vertex.parameters;
    if (!vertexVoid) out += "out " + vertex.result + " gpuspy_result" + vertex.semantic + ", ";
    out += at + "out GpuspyVaryings gpuspy_out)\n{\n    gpuspyVertexBegin();\n    ";
    if (!vertexVoid) out += "gpuspy_result = ";
    out += vertex.name + "(" + vertex.arguments + ");\n    gpuspy_out = gpuspy_varyings;\n";
    // A shape: see gpuspyShapePosition in gpuspy.slang.
    if (!vertex.position.empty())
        out += "    " + vertex.position + " = gpuspyShapePosition(" + vertex.position + ");\n";
    return out + "}\n\n";
}

// The same around a geometry shader, whose outputs are what it appends to
// its stream: gpuspy's entry point takes a stream of vertices that carry the
// watches along and hands the shader's own a stream that fills them in (see
// gpuspy.slang). `primitive` is what the shader takes ("triangle").
std::string geometryWrapper(slang::EntryPointReflection* entry, const std::string& path,
                            const std::string& primitive, uint32_t maxVertices, uint32_t invocations, bool& shapes) {
    using Kind = slang::TypeReflection::Kind;
    const std::string name = entry->getName() ? entry->getName() : "";
    auto fail = [&](const std::string& what) {
        return CompileError(path + ": a watch in the geometry shader needs gpuspy to call '" + name +
                            "' from an entry point of its own, and it cannot write that: " + what);
    };
    std::string parameters, arguments, stream, flavour, element, position;
    for (unsigned i = 0; i < entry->getParameterCount(); i++) {
        auto* layout = entry->getParameterByIndex(i);
        auto* variable = layout->getVariable();
        auto* type = variable ? variable->getType() : nullptr;
        const std::string parameter = variable && variable->getName() ? variable->getName() : "";
        const std::string typeName = fullName(type);
        if (parameter.empty() || typeName.empty()) throw fail("parameter " + std::to_string(i + 1) + " has no name or type");
        if (i) parameters += ", ", arguments += ", ";
        if (type->getKind() == Kind::OutputStream) {
            if (!stream.empty()) throw fail("it has two streams");
            // "TriangleStream<GeometryOutput>"
            const size_t open = typeName.find('<'), close = typeName.rfind('>');
            if (open == std::string::npos || close == std::string::npos || close < open)
                throw fail("the type of '" + parameter + "' is written in a way it does not know");
            stream = parameter;
            flavour = typeName.substr(0, open);
            element = typeName.substr(open + 1, close - open - 1);
            parameters += "inout " + flavour + "<GpuspyCarried<" + element + " > > " + parameter;
            arguments += "gpuspy_stream";
            position = positionAmong(layout->getTypeLayout()->getElementTypeLayout());
        } else if (type->getKind() == Kind::Array && layout->getCategory() == slang::ParameterCategory::VaryingInput) {
            // The vertices of the primitive: "triangle VertexOutput input[3]".
            parameters += primitive + " " + fullName(type->getElementType()) + " " + parameter + "[" +
                          std::to_string(type->getElementCount()) + "]";
            arguments += parameter;
        } else {
            parameters += typeName + " " + parameter + semanticOf(layout);
            arguments += parameter;
        }
    }
    if (stream.empty()) throw fail("it has no stream to append vertices to");
    std::string out = "#undef TriangleStream\n#undef LineStream\n#undef PointStream\n";
    // A shape: each vertex is put where the watch has it as it is appended
    // (see IGpuspyPlaced in gpuspy.slang).
    shapes = !position.empty();
    out += "extension " + element + " : IGpuspyPlaced\n{\n    [mutating] void gpuspyPlace()\n    {\n";
    if (shapes) out += "        this." + position + " = gpuspyShapePosition(this." + position + ");\n";
    out += "    }\n}\n\n";
    out += "[shader(\"geometry\")]\n[maxvertexcount(" + std::to_string(maxVertices) + ")]\n";
    if (invocations > 1) out += "[instance(" + std::to_string(invocations) + ")]\n";
    out += std::string("void ") + kGeometryWrapper + "(" + parameters + ")\n{\n    gpuspyVertexBegin();\n";
    out += "    Gpuspy" + flavour + "<" + element + " > gpuspy_stream;\n    gpuspy_stream.inner = " + stream + ";\n";
    out += "    " + name + "(" + arguments + ");\n}\n\n";
    return out;
}

// The two around a mesh shader and the fragment shader after it. What a mesh
// shader watched goes with its primitives: `watches` values that every
// triangle it made gets, at `location` and after. `topology`, `threads` and
// `maxPrimitives` are the mesh shader's own.
std::string meshWrappers(slang::EntryPointReflection* entry, const std::string& path, const std::string& source,
                         const Signature& fragment, uint32_t watches, uint32_t location, const std::string& topology,
                         const uint32_t threads[3], uint32_t maxPrimitives, bool place, bool& shapes) {
    using Kind = slang::TypeReflection::Kind;
    const std::string name = entry->getName() ? entry->getName() : "";
    auto fail = [&](const std::string& what) {
        return CompileError(path + ": a watch in the mesh shader needs gpuspy to call '" + name +
                            "' from an entry point of its own, and it cannot write that: " + what);
    };
    std::string parameters, arguments, placed;
    for (unsigned i = 0; i < entry->getParameterCount(); i++) {
        auto* layout = entry->getParameterByIndex(i);
        auto* variable = layout->getVariable();
        auto* type = variable ? variable->getType() : nullptr;
        const std::string parameter = variable && variable->getName() ? variable->getName() : "";
        const std::string typeName = fullName(type);
        if (parameter.empty() || typeName.empty()) throw fail("parameter " + std::to_string(i + 1) + " has no name or type");
        // Where a vertex has its position: "outVertices[gpuspy_i].clipPosition".
        if (type->getKind() == Kind::MeshOutput && typeName.rfind("OutputVertices", 0) == 0) {
            const std::string position = positionAmong(layout->getTypeLayout()->getElementTypeLayout());
            if (!position.empty()) placed = parameter + "[gpuspy_i]." + position;
        }
        // What a task shader sent is the one thing a mesh shader is handed.
        if (type->getKind() != Kind::MeshOutput && layout->getCategory() == slang::ParameterCategory::VaryingInput) {
            parameters += "in payload " + typeName + " " + parameter + ", ";
        } else if (type->getKind() == Kind::MeshOutput) {
            // An output is written as OutputVertices<T, N> or, the older
            // way, as `out vertices T name[N]`. The compiler takes the two
            // for different types, so gpuspy's entry point writes each the
            // way the shader's own does.
            const std::regex older("\\bout\\s+(vertices|indices|primitives)\\b[^,;(){}]*\\b" + parameter + "\\s*\\[");
            const size_t open = typeName.find('<'), comma = typeName.rfind(','), close = typeName.rfind('>');
            if (std::regex_search(source, older) && open != std::string::npos && comma != std::string::npos &&
                close != std::string::npos && open < comma && comma < close) {
                const std::string kind = typeName.substr(0, open);
                const std::string word = kind == "OutputVertices" ? "vertices" : kind == "OutputIndices" ? "indices" : "primitives";
                std::string count = typeName.substr(comma + 1, close - comma - 1);
                count.erase(0, count.find_first_not_of(' '));
                parameters += "out " + word + " " + typeName.substr(open + 1, comma - open - 1) + " " + parameter + "[" +
                              count + "], ";
            } else {
                parameters += typeName + " " + parameter + ", ";
            }
        } else {
            parameters += typeName + " " + parameter + semanticOf(layout) + ", ";
        }
        arguments += std::string(i ? ", " : "") + parameter;
    }
    const std::string at = "[[vk::location(" + std::to_string(location) + ")]] ";
    const uint32_t kinds = (watches + 3) / 4;
    std::string fields, pack, unpack;
    for (uint32_t i = 0; i < watches; i++) {
        const std::string n = std::to_string(i);
        fields += "    float4 v" + n + ";\n";
        pack += "    gpuspy_carried.v" + n + " = gpuspy_varyings.first[" + n + "];\n";
        unpack += "    gpuspy_arrived.blended[" + n + "] = gpuspy_in.v" + n + ";\n    gpuspy_arrived.first[" + n +
                  "] = gpuspy_in.v" + n + ";\n";
    }
    for (uint32_t i = 0; i < kinds; i++) {
        const std::string n = std::to_string(i);
        fields += "    nointerpolation uint4 m" + n + ";\n";
        pack += "    gpuspy_carried.m" + n + " = gpuspy_varyings.meta[" + n + "];\n";
        unpack += "    gpuspy_arrived.meta[" + n + "] = gpuspy_in.m" + n + ";\n";
    }
    std::string out = "#undef SetMeshOutputCounts\nstruct GpuspyPrimitive\n{\n" + fields + "};\n\n";
    out += "[shader(\"mesh\")]\n[outputtopology(\"" + topology + "\")]\n[numthreads(" + std::to_string(threads[0]) + ", " +
           std::to_string(threads[1]) + ", " + std::to_string(threads[2]) + ")]\n";
    out += std::string("void ") + kMeshWrapper + "(" + parameters + at + "OutputPrimitives<GpuspyPrimitive, " +
           std::to_string(maxPrimitives) + "> gpuspy_out)\n{\n    gpuspyVertexBegin();\n    gpuspy_primitives = 0;\n";
    // A shape: the vertices the shader gave a position of (WATCH_SHAPE_AT)
    // are moved there once it has run.
    shapes = place && !placed.empty();
    if (shapes) out += "    gpuspyPlaceBegin();\n";
    out += "    " + name + "(" + arguments + ");\n";
    if (shapes)
        out += "    for (uint gpuspy_i = 0; gpuspy_i < GPUSPY_MESH_VERTICES; gpuspy_i++)\n"
               "        if (gpuspy_isPlaced[gpuspy_i]) " + placed + " = gpuspy_placed[gpuspy_i];\n";
    out += "    GpuspyPrimitive gpuspy_carried;\n" + pack;
    out += "    for (uint gpuspy_i = 0; gpuspy_i < gpuspy_primitives; gpuspy_i++) gpuspy_out[gpuspy_i] = gpuspy_carried;\n}\n\n";

    out += std::string("[shader(\"fragment\")]\n") + fragment.result + " " + kFragmentWrapper + "(" + fragment.parameters +
           at + "GpuspyPrimitive gpuspy_in)" + fragment.semantic + "\n{\n    GpuspyVaryings gpuspy_arrived;\n" + unpack +
           "    gpuspyStoreVaryings(gpuspy_arrived);\n    ";
    if (fragment.result != "void") out += "return ";
    out += fragment.name + "(" + fragment.arguments + ");\n}\n";
    return out;
}

// The entry point gpuspy puts around the fragment shader's, which writes
// what arrives at `location` to the watch images.
std::string fragmentWrapper(const Signature& fragment, uint32_t location) {
    const std::string at = "[[vk::location(" + std::to_string(location) + ")]] ";
    const bool fragmentVoid = fragment.result == "void";
    std::string out = std::string("[shader(\"fragment\")]\n") + fragment.result + " " + kFragmentWrapper + "(" +
                      fragment.parameters + at + "GpuspyVaryings gpuspy_in)" + fragment.semantic +
                      "\n{\n    gpuspyStoreVaryings(gpuspy_in);\n    ";
    if (!fragmentVoid) out += "return ";
    out += fragment.name + "(" + fragment.arguments + ");\n}\n";
    return out;
}

// The shader's source with the [shader("...")] in front of the carrier's and
// the fragment shader's entry points blanked out, which leaves them ordinary
// functions: the compiler does not survive an entry point calling another.
// Every line keeps its length, so messages still point at the right place.
std::string withoutEntryPoints(const std::string& source, Stage carrier) {
    const std::regex attribute(std::string(R"re(\[\s*shader\s*\(\s*"()re") + stageName(carrier) +
                               R"re(|fragment|pixel)"\s*\)\s*\])re");
    // A [numthreads] is enough for the compiler to take a function for an
    // entry point, so a mesh shader's goes too.
    const std::regex threads(R"re(\[\s*numthreads\s*\([^)]*\)\s*\])re");
    std::string out = source;
    auto blank = [&](size_t from, size_t length) {
        for (size_t i = 0; i < length; i++)
            if (out[from + i] != '\n') out[from + i] = ' ';
    };
    for (std::sregex_iterator it(source.begin(), source.end(), attribute), end; it != end; ++it) {
        blank((size_t)it->position(), (size_t)it->length());
        if (carrier != Stage::Mesh || it->str().find("mesh") == std::string::npos) continue;
        // The attributes of the same function: from the end of whatever is
        // before them to where its body starts.
        size_t from = source.find_last_of("};", (size_t)it->position());
        from = from == std::string::npos ? 0 : from + 1;
        size_t to = source.find('{', (size_t)it->position());
        if (to == std::string::npos) to = source.size();
        for (std::sregex_iterator inner(source.begin() + (ptrdiff_t)from, source.begin() + (ptrdiff_t)to, threads);
             inner != end; ++inner)
            blank(from + (size_t)inner->position(), (size_t)inner->length());
    }
    return out;
}

// A float, or a vector of them: what an RWTexture2D must hold to be a picture.
bool isFloatTexel(slang::TypeReflection* type) {
    if (!type) return false;
    if (type->getKind() == slang::TypeReflection::Kind::Vector) type = type->getElementType();
    return type && type->getKind() == slang::TypeReflection::Kind::Scalar &&
           type->getScalarType() == slang::TypeReflection::Float32;
}

// The name a [format("...")] attribute gives a format; "" for none given.
std::string imageFormatName(SlangImageFormat format) {
    if (format == SLANG_IMAGE_FORMAT_unknown) return {};
    switch (format) {
#define SLANG_FORMAT(NAME, DESC) \
    case SLANG_IMAGE_FORMAT_##NAME: return #NAME;
#include <slang-image-format-defs.h>
#undef SLANG_FORMAT
    default: return "unknown";
    }
}

bool isInternal(const char* name) {
    return name && std::string(name).rfind("gpuspy_", 0) == 0;
}

// Watch keys look like "watch|70|albedo" (see gpuspy.slang).
bool parseWatchKey(const std::string& key, Watch& w) {
    size_t a = key.find('|');
    size_t b = a == std::string::npos ? a : key.find('|', a + 1);
    if (b == std::string::npos) return false;
    std::string kind = key.substr(0, a);
    std::string line = key.substr(a + 1, b - a - 1);
    const bool named = kind == "named" || kind == "shapenamed" || kind == "shapeatnamed";
    w.perVertex = kind == "shapeat" || kind == "shapeatnamed";
    w.shape = w.perVertex || kind == "shape" || kind == "shapenamed";
    if (kind != "watch" && kind != "trigger" && !named && !w.shape) return false;
    if (line.empty() || line.find_first_not_of("0123456789") != std::string::npos) return false;
    w.name = key.substr(b + 1);
    // A name that was not the first argument of its macro comes with the
    // space that followed the comma.
    while (!w.name.empty() && w.name.front() == ' ') w.name.erase(0, 1);
    while (!w.name.empty() && w.name.back() == ' ') w.name.pop_back();
    if (named && w.name.size() >= 2 && w.name.front() == '"' && w.name.back() == '"')
        w.name = w.name.substr(1, w.name.size() - 2);
    w.line = (uint32_t)std::stoul(line);
    w.trigger = kind == "trigger";
    w.hash = spComputeStringHash(key.data(), key.size());
    return true;
}

// The operand of an execution mode a SPIR-V module declares (1 for a mode
// that has none), or 0 when it does not declare the mode.
uint32_t executionMode(const std::vector<uint32_t>& spirv, uint32_t mode) {
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        if (opcode == 16 && count >= 3 && spirv[at + 2] == mode) return count >= 4 ? spirv[at + 3] : 1;
        at += count;
    }
    return 0;
}

// How many threads a group of a compute, task or mesh shader has.
void localSizeOf(const std::vector<uint32_t>& spirv, uint32_t out[3]) {
    out[0] = out[1] = out[2] = 1;
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        if (opcode == 16 && count >= 6 && spirv[at + 2] == 17) // OpExecutionMode LocalSize
            for (int i = 0; i < 3; i++) out[i] = std::max(spirv[at + 3 + i], 1u);
        at += count;
    }
}

// The locations a mesh shader writes once for each primitive rather than for
// each vertex.
std::set<uint32_t> perPrimitiveLocations(const std::vector<uint32_t>& spirv) {
    const uint32_t opDecorate = 71, location = 30, perPrimitive = 5271;
    std::map<uint32_t, uint32_t> locations;
    std::set<uint32_t> flagged, out;
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        if (opcode == opDecorate && count >= 4 && spirv[at + 2] == location) locations[spirv[at + 1]] = spirv[at + 3];
        if (opcode == opDecorate && count >= 3 && spirv[at + 2] == perPrimitive) flagged.insert(spirv[at + 1]);
        at += count;
    }
    for (uint32_t id : flagged)
        if (locations.count(id)) out.insert(locations[id]);
    return out;
}

// Tells a fragment shader which of its inputs come once for each primitive:
// those at `locations`. Vulkan wants both sides to say so, and Slang has no
// way to write it in a fragment shader.
void markPerPrimitive(std::vector<uint32_t>& spirv, const std::set<uint32_t>& locations) {
    if (locations.empty()) return;
    const uint32_t opCapability = 17, opExtension = 10, opDecorate = 71, opVariable = 59;
    const uint32_t location = 30, perPrimitive = 5271, meshShading = 5283, input = 1;
    std::set<uint32_t> inputs, already;
    bool capable = false, extended = false;
    size_t lastCapability = 0;
    const char extensionName[] = "SPV_EXT_mesh_shader";
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        if (opcode == opCapability) {
            lastCapability = at + count;
            capable = capable || spirv[at + 1] == meshShading;
        }
        if (opcode == opExtension && !strncmp((const char*)&spirv[at + 1], extensionName, (count - 1) * 4)) extended = true;
        if (opcode == opVariable && count >= 4 && spirv[at + 3] == input) inputs.insert(spirv[at + 2]);
        if (opcode == opDecorate && count >= 3 && spirv[at + 2] == perPrimitive) already.insert(spirv[at + 1]);
        at += count;
    }
    std::vector<uint32_t> out(spirv.begin(), spirv.begin() + 5);
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) {
            out.insert(out.end(), spirv.begin() + (ptrdiff_t)at, spirv.end());
            break;
        }
        out.insert(out.end(), spirv.begin() + (ptrdiff_t)at, spirv.begin() + (ptrdiff_t)(at + count));
        at += count;
        if (at == lastCapability) {
            if (!capable) out.insert(out.end(), {(2u << 16) | opCapability, meshShading});
            if (!extended) {
                std::vector<uint32_t> words((sizeof extensionName + 3) / 4, 0);
                memcpy(words.data(), extensionName, sizeof extensionName);
                out.push_back((uint32_t)((words.size() + 1) << 16) | opExtension);
                out.insert(out.end(), words.begin(), words.end());
            }
        }
        const size_t from = at - count;
        if (opcode == opDecorate && count >= 4 && spirv[from + 2] == location && locations.count(spirv[from + 3]) &&
            inputs.count(spirv[from + 1]) && !already.count(spirv[from + 1]))
            out.insert(out.end(), {(3u << 16) | opDecorate, spirv[from + 1], perPrimitive});
    }
    spirv = std::move(out);
}

// What a geometry shader takes, as its input is written in the shader.
std::string geometryInputOf(const std::vector<uint32_t>& spirv) {
    if (executionMode(spirv, 19)) return "point";
    if (executionMode(spirv, 20)) return "line";
    if (executionMode(spirv, 21)) return "lineadj";
    if (executionMode(spirv, 23)) return "triangleadj";
    return "triangle";
}

// What a domain shader's patches are, from its code: "tri", "quad" or "isoline".
std::string patchDomainOf(const std::vector<uint32_t>& spirv) {
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        if (opcode == 16 && count >= 3) { // OpExecutionMode
            if (spirv[at + 2] == 22) return "tri";
            if (spirv[at + 2] == 24) return "quad";
            if (spirv[at + 2] == 25) return "isoline";
        }
        at += count;
    }
    return "tri";
}

// Takes the spacing and the winding out of a domain shader's code. In the
// shader both are written on the hull shader, and Vulkan wants the two stages
// to agree where both say something; Slang gives the domain shader a spacing
// of its own (equal), which contradicts any other the hull shader asks for.
void dropSpacingAndWinding(std::vector<uint32_t>& spirv) {
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t count = spirv[at] >> 16, opcode = spirv[at] & 0xffff;
        if (count == 0) break;
        // OpExecutionMode with SpacingEqual, SpacingFractionalEven,
        // SpacingFractionalOdd, VertexOrderCw or VertexOrderCcw.
        if (opcode == 16 && count >= 3 && spirv[at + 2] >= 1 && spirv[at + 2] <= 5) {
            spirv.erase(spirv.begin() + (ptrdiff_t)at, spirv.begin() + (ptrdiff_t)(at + count));
            continue;
        }
        at += count;
    }
}

// How many control points a hull shader's patches have: the N of its
// InputPatch<T, N> parameter.
uint32_t patchPointsOf(slang::EntryPointReflection* hull) {
    for (unsigned i = 0; i < hull->getParameterCount(); i++) {
        auto* variable = hull->getParameterByIndex(i)->getVariable();
        const std::string type = variable ? fullName(variable->getType()) : "";
        if (type.rfind("InputPatch<", 0) != 0) continue;
        const size_t comma = type.rfind(',');
        if (comma != std::string::npos) return (uint32_t)std::strtoul(type.c_str() + comma + 1, nullptr, 10);
    }
    return 3;
}

std::vector<uint32_t> spirvOf(Build& b, int entryIndex) {
    ComPtr<slang::IBlob> code, diag;
    SlangResult r = b.program->getEntryPointCode(entryIndex, 0, code.writeRef(), diag.writeRef());
    b.diagnostics += blobText(diag);
    if (SLANG_FAILED(r) || !code) throw CompileError(b.diagnostics);
    const uint32_t* words = (const uint32_t*)code->getBufferPointer();
    return std::vector<uint32_t>(words, words + code->getBufferSize() / 4);
}

} // namespace

static ShaderProgram compileProgram(slang::IGlobalSession* global, const std::string& path,
                                    const CompileOptions& options);

std::vector<std::string> ShaderProgram::rayShaderNames(Stage stage) const {
    std::vector<std::string> names;
    for (auto& shader : rayShaders)
        if (shader.stage == stage) names.push_back(shader.name);
    return names;
}

uint32_t ShaderProgram::hitGroupCount() const {
    return (uint32_t)(std::max<size_t>(rayShaderNames(Stage::ClosestHit).size(), 1) *
                      (rayShaderNames(Stage::AnyHit).size() + 1));
}

uint32_t ShaderProgram::hitGroup(const std::string& closest, const std::string& any) const {
    auto place = [&](Stage stage, const std::string& name, const char* attribute) {
        const std::vector<std::string> names = rayShaderNames(stage);
        for (size_t i = 0; i < names.size(); i++)
            if (names[i] == name) return (uint32_t)i;
        std::string has;
        for (auto& n : names) has += (has.empty() ? "" : ", ") + n;
        throw std::runtime_error("the shader has no [shader(\"" + std::string(attribute) + "\")] entry point named '" +
                                 name + "'" + (has.empty() ? "; it has none at all" : "; it has " + has));
    };
    const uint32_t anys = (uint32_t)rayShaderNames(Stage::AnyHit).size();
    const uint32_t c = closest.empty() ? 0 : place(Stage::ClosestHit, closest, "closesthit");
    const uint32_t a = any.empty() ? 0 : place(Stage::AnyHit, any, "anyhit") + 1;
    return c * (anys + 1) + a;
}

int ShaderProgram::shapeSlot(size_t watch) const {
    if (!shapes || watch >= watches.size() || !watches[watch].carried || watches[watch].trigger) return -1;
    if (carrier == Stage::Mesh && !watches[watch].perVertex) return -1;
    int slot = 0;
    for (size_t i = 0; i < watch; i++) slot += watches[i].carried;
    return slot;
}

std::string Watch::stage() const {
    std::string out;
    for (uint32_t i = 0; i < (uint32_t)Stage::Count; i++)
        if (stages & (1u << i)) out += std::string(out.empty() ? "" : " and ") + stageName((Stage)i);
    return out.empty() ? "none" : out;
}

ShaderProgram Compiler::compile(const std::string& path, const CompileOptions& options) {
    try {
        return compileProgram(impl_->global, path, options);
    } catch (const CompileError& e) {
        // Slang reports a watch in a stage that cannot have one in terms of
        // the helper functions; say what it means for the user.
        std::string message = e.what();
        if (message.find("gpuspyWatchShape") != std::string::npos)
            message += "\ngpuspy: WATCH_SHAPE and WATCH_SHAPE_AS take a float2, float3 or float4; WATCH_SHAPE_AT and "
                       "WATCH_SHAPE_AT_AS take the number of a vertex first, then one of those.";
        if (message.find("gpuspyFragCoord") != std::string::npos || message.find("gpuspyThreadId") != std::string::npos)
            message += "\ngpuspy: WATCH, WATCH_AS and CAPTURE_IF can only be used in a vertex, domain, geometry, mesh, "
                       "fragment or compute shader, or one that traces rays (and functions it calls).";
        throw CompileError(message);
    }
}

std::vector<std::vector<uint32_t>> Compiler::compileCompute(const std::string& path,
                                                            const std::vector<std::string>& entries) {
    std::ifstream file(path);
    if (!file) throw CompileError("cannot open shader '" + path + "'");
    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string source = buffer.str();

    slang::TargetDesc target;
    target.format = SLANG_SPIRV;
    target.profile = impl_->global->findProfile("spirv_1_5");
    slang::SessionDesc desc;
    desc.targets = &target;
    desc.targetCount = 1;
    ComPtr<slang::ISession> session;
    if (SLANG_FAILED(impl_->global->createSession(desc, session.writeRef())))
        throw CompileError("could not create a Slang session");

    ComPtr<slang::IBlob> diag;
    std::string moduleName = std::filesystem::path(path).stem().string();
    slang::IModule* module =
        session->loadModuleFromSourceString(moduleName.c_str(), path.c_str(), source.c_str(), diag.writeRef());
    if (!module) throw CompileError(path + ":\n" + blobText(diag));

    std::vector<std::vector<uint32_t>> out;
    for (auto& name : entries) {
        auto fail = [&](slang::IBlob* blob) {
            return CompileError(path + ": " + name + ":\n" + blobText(blob));
        };
        ComPtr<slang::IEntryPoint> entry;
        if (SLANG_FAILED(module->findEntryPointByName(name.c_str(), entry.writeRef())) || !entry)
            throw CompileError(path + ": no entry point named " + name);
        slang::IComponentType* parts[2] = {module, entry.get()};
        ComPtr<slang::IComponentType> composed, linked;
        diag = nullptr;
        if (SLANG_FAILED(session->createCompositeComponentType(parts, 2, composed.writeRef(), diag.writeRef())))
            throw fail(diag);
        diag = nullptr;
        if (SLANG_FAILED(composed->link(linked.writeRef(), diag.writeRef()))) throw fail(diag);
        ComPtr<slang::IBlob> code;
        diag = nullptr;
        if (SLANG_FAILED(linked->getEntryPointCode(0, 0, code.writeRef(), diag.writeRef())) || !code)
            throw fail(diag);
        const uint32_t* words = (const uint32_t*)code->getBufferPointer();
        out.emplace_back(words, words + code->getBufferSize() / 4);
    }
    return out;
}

static ShaderProgram compileProgram(slang::IGlobalSession* global, const std::string& path,
                                    const CompileOptions& options) {
    std::ifstream file(path);
    if (!file) throw CompileError("cannot open shader '" + path + "'");
    std::stringstream buffer;
    buffer << file.rdbuf();

    // WATCH and friends work without an #include in the shader: gpuspy.slang is
    // put in front of the source. #line keeps the shader's own file name and
    // line numbers in compiler messages and in the watch keys.
    std::string quoted;
    for (char c : path) {
        if (c == '\\' || c == '"') quoted += '\\';
        quoted += c;
    }
    std::string source = "#include \"gpuspy.slang\"\n#line 1 \"" + quoted + "\"\n" + buffer.str();

    ShaderProgram out;
    out.path = path;
    out.columnMajor = options.columnMajor;

    // Pass 1: find out what the shader watches, in which stage, and which
    // descriptor sets it uses.
    uint32_t firstFreeSet = 0;
    Interface original;
    std::string wrappers;
    std::vector<std::string> only;
    uint32_t wrapperLocation = 0;
    {
        Build probe = build(global, path, source, options, {{"GPUSPY", "1"}, {"GPUSPY_PROBE", "1"}});
        for (SlangUInt i = 0; i < probe.layout->getHashedStringCount(); i++) {
            size_t size = 0;
            const char* chars = probe.layout->getHashedString(i, &size);
            Watch w;
            if (parseWatchKey(std::string(chars, size), w)) out.watches.push_back(w);
        }
        // A watch leaves its key in the code of each stage that reaches it
        // in this build (see gpuspyStore).
        bool anyCarried = false;
        const bool compute = probe.computeIndex >= 0;
        const bool tessellated = probe.hullIndex >= 0;
        const bool geometry = probe.geometryIndex >= 0;
        const bool meshed = probe.meshIndex >= 0;
        out.carrier = meshed ? Stage::Mesh : geometry ? Stage::Geometry : tessellated ? Stage::Domain : Stage::Vertex;
        uint32_t meshThreads[3] = {1, 1, 1};
        std::string meshTopology = "triangle";
        if (meshed) {
            const std::vector<uint32_t> code = spirvOf(probe, probe.meshIndex);
            out.meshVertices = executionMode(code, 26);     // OutputVertices
            out.meshPrimitives = executionMode(code, 5270); // OutputPrimitivesEXT
            localSizeOf(code, meshThreads);
            meshTopology = executionMode(code, 27) ? "point" : executionMode(code, 5269) ? "line" : "triangle";
        }
        if (tessellated) {
            out.patchDomain = patchDomainOf(spirvOf(probe, probe.domainIndex));
            out.patchPoints = patchPointsOf(probe.layout->getEntryPointByIndex(probe.hullIndex));
        }
        uint32_t geometryInvocations = 1;
        if (geometry) {
            const std::vector<uint32_t> code = spirvOf(probe, probe.geometryIndex);
            out.geometryInput = geometryInputOf(code);
            out.geometryVertices = executionMode(code, 26); // OutputVertices
            geometryInvocations = std::max(executionMode(code, 0), 1u); // Invocations
        }
        const bool traced = !probe.rays.empty();
        if (compute)
            for (auto& w : out.watches) w.stages = 1u << (uint32_t)Stage::Compute;
        for (auto& ray : probe.rays) {
            if (out.watches.empty()) break;
            const std::vector<uint32_t> keys = constantsOf(spirvOf(probe, ray.first));
            for (auto& w : out.watches)
                if (std::find(keys.begin(), keys.end(), w.hash) != keys.end()) w.stages |= 1u << (uint32_t)ray.second;
        }
        if (!out.watches.empty() && !compute && !traced) {
            for (Stage stage : {Stage::Vertex, Stage::Hull, Stage::Domain, Stage::Geometry, Stage::Task, Stage::Mesh,
                                Stage::Fragment}) {
                if (probe.indexOf(stage) < 0) continue;
                const std::vector<uint32_t> keys = constantsOf(spirvOf(probe, probe.indexOf(stage)));
                for (auto& w : out.watches)
                    if (std::find(keys.begin(), keys.end(), w.hash) != keys.end()) w.stages |= 1u << (uint32_t)stage;
            }
            for (auto& w : out.watches) {
                // Only the stage right before the fragment shader hands its
                // outputs to the pixels; the ones before it hand theirs to
                // another stage.
                for (Stage stage : {Stage::Vertex, Stage::Hull, Stage::Domain, Stage::Task}) {
                    if (stage == out.carrier || !w.in(stage)) continue;
                    const std::string with = meshed ? "a mesh shader" : geometry ? "a geometry shader" : "tessellation";
                    const std::string advice =
                        meshed     ? "Watch it in the mesh shader, which gets what the task shader sends."
                        : geometry ? "Watch it in the geometry shader, which gets the vertices as inputs."
                                   : "Watch it in the domain shader, which gets the control points and the patch "
                                     "constants as inputs.";
                    throw CompileError(path + ": line " + std::to_string(w.line) + ": '" + w.name +
                                       "' is watched in the " + stageName(stage) + " shader of a shader with " + with +
                                       ", and gpuspy cannot take a value from there to the pixels yet. " + advice);
                }
                w.carried = w.in(out.carrier);
                anyCarried = anyCarried || w.carried;
            }
        }
        if (!compute && !traced) original = interfaceOf(probe);
        if (anyCarried) {
            uint32_t next = 0;
            for (uint32_t location : original.carrierOut) next = std::max(next, location + 1);
            if (geometry) {
                // What carries the watches follows the shader's own in the
                // vertices it appends, which puts it right after them; the
                // fragment shader has to find it there.
                for (uint32_t location : original.fragmentIn)
                    if (location >= next)
                        throw CompileError(path + ": the fragment shader reads location " + std::to_string(location) +
                                           ", which the geometry shader does not write; with a watch in the "
                                           "geometry shader gpuspy needs the locations after its outputs");
            } else {
                for (uint32_t location : original.fragmentIn) next = std::max(next, location + 1);
            }
            wrapperLocation = next;
            auto* carrier = probe.layout->getEntryPointByIndex(probe.indexOf(out.carrier));
            const Signature fragment = signatureOf(probe.layout->getEntryPointByIndex(probe.fragmentIndex), path);
            uint32_t carried = 0;
            for (auto& w : out.watches) carried += w.carried;
            if (meshed) {
                bool place = false;
                for (auto& w : out.watches) place = place || (w.carried && w.perVertex);
                wrappers = kWrapperBanner + meshWrappers(carrier, path, source, fragment, carried, wrapperLocation,
                                                         meshTopology, meshThreads, out.meshPrimitives, place,
                                                         out.shapes);
            } else {
                if (geometry)
                    wrappers = geometryWrapper(carrier, path, out.geometryInput, out.geometryVertices,
                                               geometryInvocations, out.shapes);
                else {
                    const Signature signature = signatureOf(carrier, path);
                    out.shapes = !signature.position.empty();
                    wrappers = carrierWrapper(signature,
                                              tessellated ? "[shader(\"domain\")]\n[domain(\"" + out.patchDomain + "\")]"
                                                          : "[shader(\"vertex\")]",
                                              tessellated ? kDomainWrapper : kVertexWrapper, wrapperLocation);
                }
                wrappers = kWrapperBanner + wrappers + fragmentWrapper(fragment, wrapperLocation);
            }
            // The entry points of the real build: the shader's own for the
            // stages before the carrier, then gpuspy's two.
            for (Stage stage : {Stage::Vertex, Stage::Hull, Stage::Domain, Stage::Task})
                if (stage != out.carrier && probe.indexOf(stage) >= 0) only.push_back(probe.nameOf(stage));
            only.push_back(meshed ? kMeshWrapper : geometry ? kGeometryWrapper : tessellated ? kDomainWrapper : kVertexWrapper);
            only.push_back(kFragmentWrapper);
        }
        for (unsigned i = 0; i < probe.layout->getParameterCount(); i++) {
            auto* p = probe.layout->getParameterByIndex(i);
            if (isInternal(p->getName())) continue;
            if (p->getCategory() == slang::ParameterCategory::DescriptorTableSlot)
                firstFreeSet = std::max(firstFreeSet, p->getBindingSpace() + 1);
        }
    }
    std::stable_sort(out.watches.begin(), out.watches.end(),
                     [](const Watch& a, const Watch& b) { return a.line < b.line; });
    for (size_t i = 0; i < out.watches.size(); i++) {
        out.watches[i].layer = (uint32_t)i;
        // The shader only knows a watch by its hash, so two watches must not share one.
        for (size_t j = 0; j < i; j++)
            if (out.watches[j].hash == out.watches[i].hash)
                throw CompileError(path + ": the watches on lines " + std::to_string(out.watches[j].line) +
                                   " and " + std::to_string(out.watches[i].line) +
                                   " hash to the same value; rename one with WATCH_AS");
    }

    // Pass 2: the real build. With watches, tell the shader which set to use and
    // how to turn a key hash into a layer index.
    std::vector<std::pair<std::string, std::string>> macros;
    if (!out.watches.empty()) {
        std::string table = "(";
        for (auto& w : out.watches) {
            char entry[64];
            snprintf(entry, sizeof entry, "h==0x%08xu?%uu:", w.hash, w.layer);
            table += entry;
        }
        table += "0xffffffffu)";
        out.spySet = firstFreeSet;
        macros = {{"GPUSPY", "1"},
                  {"GPUSPY_SET", std::to_string(out.spySet)},
                  {"GPUSPY_INDEX_TABLE", table}};
    }
    uint32_t vertexWatches = 0;
    if (!wrappers.empty()) {
        // The carrier numbers its watches from 0; `slots` takes a key to
        // that number and `layers` the number to the watch's layer.
        std::string slots = "(", layers = "(";
        for (auto& w : out.watches) {
            if (!w.carried) continue;
            char entry[64];
            snprintf(entry, sizeof entry, "h==0x%08xu?%uu:", w.hash, vertexWatches);
            slots += entry;
            snprintf(entry, sizeof entry, "s==%uu?%uu:", vertexWatches, w.layer);
            layers += entry;
            vertexWatches++;
        }
        macros.push_back({"GPUSPY_VERTEX_WATCHES", std::to_string(vertexWatches)});
        macros.push_back({"GPUSPY_VERTEX_SLOT_TABLE", slots + "0xffffffffu)"});
        macros.push_back({"GPUSPY_VERTEX_LAYER_TABLE", layers + "0xffffffffu)"});
        if (out.carrier == Stage::Geometry) macros.push_back({"GPUSPY_GEOMETRY_STREAMS", "1"});
        if (out.carrier == Stage::Mesh) macros.push_back({"GPUSPY_MESH_WATCHES", "1"});
        if (out.carrier == Stage::Mesh && out.shapes)
            macros.push_back({"GPUSPY_MESH_VERTICES", std::to_string(out.meshVertices)});
    }
    Build b = wrappers.empty()
                  ? build(global, path, source, options, macros)
                  : build(global, path, withoutEntryPoints(source, out.carrier) + wrappers, options, macros, only);
    // The entry points written around the shader's own must not have moved
    // anything the mesh, the other stage or the targets rely on.
    out.varyingLocations = original.carrierOut.empty() ? 0 : original.carrierOut.back() + 1;
    if (!wrappers.empty()) {
        const std::string carrier = stageName(out.carrier);
        // Entry points that are still there were not in this file, where
        // gpuspy could have blanked them out.
        if (b.module->getDefinedEntryPointCount() != (SlangInt32)only.size())
            throw CompileError(path + ": a watch in the " + carrier + " shader needs the " + carrier +
                               " and the fragment entry point to be written in this file, as [shader(\"" + carrier +
                               "\")] and [shader(\"fragment\")], not in a file it includes");
        if (const Interface wrapped = interfaceOf(b); !(wrapped == original))
            throw CompileError(path + ": gpuspy could not add the outputs that carry the " + carrier +
                               " shader's watches without moving the shader's own inputs and outputs. Giving "
                               "every " + carrier + " output and fragment input a [[vk::location(n)]], or "
                               "none of them, usually helps; otherwise watch the value in the "
                               "fragment shader instead." + movedIn(original, wrapped, carrier) +
                               " (Slang " + slangVersion() + ".)");
        // Two locations per watch, and one for every four of their kinds
        // (see GpuspyVaryings).
        // (A mesh shader sends each watch once: one location less apiece.)
        out.varyingLocations = wrapperLocation + vertexWatches * (out.carrier == Stage::Mesh ? 1 : 2) + (vertexWatches + 3) / 4;
    }

    const bool compute = b.computeIndex >= 0;
    const bool traced = !b.rays.empty();
    if (traced) {
        for (Stage stage : {Stage::RayGeneration, Stage::Miss, Stage::ClosestHit, Stage::AnyHit})
            for (auto& ray : b.rays) {
                if (ray.second != stage) continue;
                const char* name = b.layout->getEntryPointByIndex((unsigned)ray.first)->getName();
                out.rayShaders.push_back({name ? name : "", stage, spirvOf(b, ray.first)});
            }
    } else if (compute) {
        out.computeSpirv = spirvOf(b, b.computeIndex);
        SlangUInt threads[3] = {1, 1, 1};
        b.layout->getEntryPointByIndex(b.computeIndex)->getComputeThreadGroupSize(3, threads);
        for (int i = 0; i < 3; i++) out.threads[i] = (uint32_t)std::max<SlangUInt>(threads[i], 1);
    } else {
        if (b.vertexIndex >= 0) out.vertexSpirv = spirvOf(b, b.vertexIndex);
        out.fragmentSpirv = spirvOf(b, b.fragmentIndex);
        if (b.hullIndex >= 0) {
            out.hullSpirv = spirvOf(b, b.hullIndex);
            out.domainSpirv = spirvOf(b, b.domainIndex);
            dropSpacingAndWinding(out.domainSpirv);
        }
        if (b.geometryIndex >= 0) out.geometrySpirv = spirvOf(b, b.geometryIndex);
        if (b.meshIndex >= 0) {
            out.meshSpirv = spirvOf(b, b.meshIndex);
            if (b.taskIndex >= 0) out.taskSpirv = spirvOf(b, b.taskIndex);
            markPerPrimitive(out.fragmentSpirv, perPrimitiveLocations(out.meshSpirv));
            // The threads of a group of a mesh shader make one meshlet
            // together; those of a task shader can each start one.
            uint32_t threads[3] = {1, 1, 1};
            if (!out.taskSpirv.empty()) localSizeOf(out.taskSpirv, threads);
            out.groupThreads = threads[0] * threads[1] * threads[2];
        }
    }

    std::vector<const std::vector<uint32_t>*> codes{&out.vertexSpirv, &out.hullSpirv,     &out.domainSpirv,
                                                    &out.geometrySpirv, &out.taskSpirv,   &out.meshSpirv,
                                                    &out.fragmentSpirv, &out.computeSpirv};
    for (auto& shader : out.rayShaders) codes.push_back(&shader.spirv);
    for (auto* code : codes) {
        const uint32_t rayQuery = 4472, rayQueryPositionFetch = 5391, rayTracingPositionFetch = 5336;
        out.rayQuery = out.rayQuery || hasCapability(*code, rayQuery);
        out.positionFetch = out.positionFetch || hasCapability(*code, rayQueryPositionFetch) ||
                            hasCapability(*code, rayTracingPositionFetch);
    }

    using Kind = slang::TypeReflection::Kind;
    using Category = slang::ParameterCategory;
    for (unsigned i = 0; i < b.layout->getParameterCount(); i++) {
        auto* p = b.layout->getParameterByIndex(i);
        if (isInternal(p->getName())) continue;
        auto* type = p->getTypeLayout();

        ShaderParam param;
        param.name = p->getName() ? p->getName() : "";
        param.typeName = fullName(type->getType());
        if (param.typeName.empty()) param.typeName = type->getName() ? type->getName() : "";
        Category category = p->getCategory();

        if (type->getKind() == Kind::ConstantBuffer &&
            (category == Category::DescriptorTableSlot || category == Category::PushConstantBuffer)) {
            bool push = category == Category::PushConstantBuffer;
            param.kind = push ? ParamKind::PushConstants : ParamKind::UniformBuffer;
            auto* element = type->getElementVarLayout();
            auto* elementType = element->getTypeLayout();
            param.size = (uint32_t)elementType->getSize(Category::Uniform);
            if (const char* n = elementType->getName()) param.typeName = n;
            collectFields(elementType, param.name, (uint32_t)element->getOffset(Category::Uniform),
                          push, options.columnMajor, param.fields);
        } else if (type->getKind() == Kind::SamplerState && category == Category::DescriptorTableSlot) {
            param.kind = ParamKind::Sampler;
        } else if (type->getKind() == Kind::Resource && category == Category::DescriptorTableSlot) {
            SlangResourceShape shape = type->getResourceShape();
            bool plain2D = (shape & ~SLANG_TEXTURE_COMBINED_FLAG) == SLANG_TEXTURE_2D;
            bool readOnly = type->getResourceAccess() == SLANG_RESOURCE_ACCESS_READ;
            if (shape == SLANG_ACCELERATION_STRUCTURE) {
                param.kind = ParamKind::Rays;
            } else if (shape == SLANG_STRUCTURED_BUFFER && readOnly) {
                auto* element = type->getElementTypeLayout();
                if (element) {
                    param.kind = ParamKind::Buffer;
                    param.stride = (uint32_t)element->getStride(Category::Uniform);
                    collectFields(element, "", 0, true, options.columnMajor, param.elementFields);
                    for (auto& field : param.elementFields)
                        if (field.rows > 1)
                            throw CompileError(path + ": '" + param.name + "' has a matrix in its elements ('" +
                                               field.path + "'), which gpuspy cannot fill in yet");
                }
            } else if (plain2D && readOnly) {
                param.kind = (shape & SLANG_TEXTURE_COMBINED_FLAG) ? ParamKind::CombinedTexture
                                                                   : ParamKind::Texture;
            } else if (shape == SLANG_TEXTURE_2D && type->getResourceAccess() == SLANG_RESOURCE_ACCESS_READ_WRITE &&
                       isFloatTexel(type->getResourceResultType())) {
                param.kind = ParamKind::StorageImage;
                param.imageFormat = imageFormatName(p->getImageFormat());
            }
        }
        if (category == Category::DescriptorTableSlot) {
            param.set = p->getBindingSpace();
            param.binding = p->getBindingIndex();
        }
        out.params.push_back(std::move(param));
    }

    if (!compute && !traced) {
        if (b.vertexIndex >= 0) {
            auto* vertex = b.layout->getEntryPointByIndex(b.vertexIndex);
            for (unsigned i = 0; i < vertex->getParameterCount(); i++)
                collectVertexInputs(vertex->getParameterByIndex(i), 0, out.vertexInputs);
        }

        auto* fragment = b.layout->getEntryPointByIndex(b.fragmentIndex);
        if (auto* result = fragment->getResultVarLayout())
            out.colorOutputCount = (uint32_t)result->getTypeLayout()->getSize(Category::VaryingOutput);
    }

    for (SlangInt32 i = 0; i < b.module->getDependencyFileCount(); i++)
        out.dependencies.push_back(b.module->getDependencyFilePath(i));
    out.warnings = b.diagnostics;

    return out;
}

} // namespace gpuspy
