#include "shader.h"

#include <slang.h>
#include <slang-com-ptr.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

using Slang::ComPtr;

namespace gpuspy {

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
    int fragmentIndex = -1;
    std::string diagnostics;
};

Build build(slang::IGlobalSession* global, const std::string& path, const std::string& source,
            const CompileOptions& options,
            const std::vector<std::pair<std::string, std::string>>& macros) {
    Build b;

    slang::TargetDesc target;
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("spirv_1_5");

    std::vector<std::string> paths;
    paths.push_back(std::filesystem::path(path).parent_path().string());
    for (auto& p : options.searchPaths) paths.push_back(p);
    paths.push_back(GPUSPY_SHADER_DIR);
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
    for (SlangInt32 i = 0; i < b.module->getDefinedEntryPointCount(); i++) {
        ComPtr<slang::IEntryPoint> ep;
        b.module->getDefinedEntryPoint(i, ep.writeRef());
        entries.push_back(ep);
        parts.push_back(ep.get());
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
        SlangStage stage = b.layout->getEntryPointByIndex(i)->getStage();
        if (stage == SLANG_STAGE_VERTEX && b.vertexIndex < 0) b.vertexIndex = (int)i;
        if (stage == SLANG_STAGE_FRAGMENT && b.fragmentIndex < 0) b.fragmentIndex = (int)i;
    }
    if (b.vertexIndex < 0 || b.fragmentIndex < 0)
        throw CompileError(path + ": needs one [shader(\"vertex\")] and one "
                                  "[shader(\"fragment\")] entry point");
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
    if (kind != "watch" && kind != "named" && kind != "trigger") return false;
    if (line.empty() || line.find_first_not_of("0123456789") != std::string::npos) return false;
    w.name = key.substr(b + 1);
    if (kind == "named" && w.name.size() >= 2 && w.name.front() == '"' && w.name.back() == '"')
        w.name = w.name.substr(1, w.name.size() - 2);
    w.line = (uint32_t)std::stoul(line);
    w.trigger = kind == "trigger";
    w.hash = spComputeStringHash(key.data(), key.size());
    return true;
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

ShaderProgram Compiler::compile(const std::string& path, const CompileOptions& options) {
    try {
        return compileProgram(impl_->global, path, options);
    } catch (const CompileError& e) {
        // Slang reports a watch outside the fragment stage in terms of the
        // helper function; say what it means for the user.
        std::string message = e.what();
        if (message.find("gpuspyFragCoord") != std::string::npos)
            message += "\ngpuspy: WATCH, WATCH_AS and CAPTURE_IF can only be used in the fragment "
                       "shader (and functions it calls).";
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

    // Pass 1: find out what the shader watches and which descriptor sets it uses.
    uint32_t firstFreeSet = 0;
    {
        Build probe = build(global, path, source, options, {{"GPUSPY", "1"}});
        for (SlangUInt i = 0; i < probe.layout->getHashedStringCount(); i++) {
            size_t size = 0;
            const char* chars = probe.layout->getHashedString(i, &size);
            Watch w;
            if (parseWatchKey(std::string(chars, size), w)) out.watches.push_back(w);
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
    Build b = build(global, path, source, options, macros);

    out.vertexSpirv = spirvOf(b, b.vertexIndex);
    out.fragmentSpirv = spirvOf(b, b.fragmentIndex);

    using Kind = slang::TypeReflection::Kind;
    using Category = slang::ParameterCategory;
    for (unsigned i = 0; i < b.layout->getParameterCount(); i++) {
        auto* p = b.layout->getParameterByIndex(i);
        if (isInternal(p->getName())) continue;
        auto* type = p->getTypeLayout();

        ShaderParam param;
        param.name = p->getName() ? p->getName() : "";
        param.typeName = type->getName() ? type->getName() : "";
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
            if (plain2D && readOnly)
                param.kind = (shape & SLANG_TEXTURE_COMBINED_FLAG) ? ParamKind::CombinedTexture
                                                                   : ParamKind::Texture;
        }
        if (category == Category::DescriptorTableSlot) {
            param.set = p->getBindingSpace();
            param.binding = p->getBindingIndex();
        }
        out.params.push_back(std::move(param));
    }

    auto* vertex = b.layout->getEntryPointByIndex(b.vertexIndex);
    for (unsigned i = 0; i < vertex->getParameterCount(); i++)
        collectVertexInputs(vertex->getParameterByIndex(i), 0, out.vertexInputs);

    auto* fragment = b.layout->getEntryPointByIndex(b.fragmentIndex);
    if (auto* result = fragment->getResultVarLayout())
        out.colorOutputCount = (uint32_t)result->getTypeLayout()->getSize(Category::VaryingOutput);

    for (SlangInt32 i = 0; i < b.module->getDependencyFileCount(); i++)
        out.dependencies.push_back(b.module->getDependencyFilePath(i));
    out.warnings = b.diagnostics;

    return out;
}

} // namespace gpuspy
