#include "buffers.h"

#include <cstring>
#include <stdexcept>

namespace gpuspy {

namespace {

// Writes one component of a field as the type the shader reads it as.
void put(std::vector<uint8_t>& bytes, size_t offset, ScalarKind kind, double value) {
    if (offset + 4 > bytes.size()) return;
    if (kind == ScalarKind::Float) {
        const float f = (float)value;
        memcpy(&bytes[offset], &f, 4);
    } else if (kind == ScalarKind::Int) {
        const int32_t i = (int32_t)value;
        memcpy(&bytes[offset], &i, 4);
    } else {
        const uint32_t u = kind == ScalarKind::Bool ? (value != 0) : (uint32_t)value;
        memcpy(&bytes[offset], &u, 4);
    }
}

// Where the `index`th component of a field is inside its element.
size_t componentOffset(const UniformField& field, uint32_t index) {
    const uint32_t item = index / field.cols, component = index % field.cols;
    return field.offset + (size_t)item * (field.count > 1 ? field.stride : 0) + component * 4;
}

std::string elementText(const ShaderParam& buffer) {
    std::string type = buffer.typeName;
    const size_t layout = type.find(", DefaultDataLayout");
    if (layout != std::string::npos) type.erase(layout, strlen(", DefaultDataLayout"));
    return "'" + buffer.name + "' (" + type + ")";
}

} // namespace

BufferContents packRows(const ShaderParam& buffer, const std::vector<double>& numbers, uint32_t rowSize,
                        const std::string& what, uint32_t least) {
    const uint32_t wanted = buffer.elementComponents();
    if (least == 0) least = rowSize;
    if (wanted == 0 || buffer.stride == 0) throw std::runtime_error(elementText(buffer) + " has elements gpuspy cannot fill in");
    if (wanted > rowSize || wanted < least)
        throw std::runtime_error(elementText(buffer) + " takes " + std::to_string(wanted) + " number" +
                                 (wanted == 1 ? "" : "s") + " for each element, and " + what + " " +
                                 (rowSize == 1 ? "is one number" : "is " + std::to_string(rowSize) + " numbers") +
                                 (least < rowSize ? ", of which an element can take the first " + std::to_string(least) +
                                                        " or more"
                                                  : ""));
    BufferContents out;
    out.count = (uint32_t)(numbers.size() / rowSize);
    // A buffer cannot be empty; one without elements holds one of zeros.
    out.bytes.assign((size_t)std::max(out.count, 1u) * buffer.stride, 0);
    for (uint32_t row = 0; row < out.count; row++) {
        uint32_t taken = 0;
        for (auto& field : buffer.elementFields)
            for (uint32_t i = 0; i < field.componentCount(); i++)
                put(out.bytes, (size_t)row * buffer.stride + componentOffset(field, i), field.scalar,
                    numbers[(size_t)row * rowSize + taken++]);
    }
    return out;
}

BufferContents packVertices(const ShaderParam& buffer, const std::vector<const MeshData*>& meshes,
                            const std::map<std::string, std::string>& vertexMap) {
    if (buffer.elementFields.empty() || buffer.stride == 0)
        throw std::runtime_error(elementText(buffer) + " has elements gpuspy cannot fill in");
    BufferContents out;
    for (const MeshData* mesh : meshes) out.count += mesh->vertexCount;
    out.bytes.assign((size_t)std::max(out.count, 1u) * buffer.stride, 0);

    for (auto& field : buffer.elementFields) {
        // A buffer of bare vectors has no field names: it holds positions.
        std::string attribute = field.path.empty() ? "position" : std::string();
        auto mapped = vertexMap.find(field.path);
        if (mapped != vertexMap.end()) attribute = mapped->second;
        else if (attribute.empty()) attribute = guessStream(field.path, "");
        bool found = false;
        uint32_t first = 0;
        for (const MeshData* mesh : meshes) {
            const MeshStream* stream = attribute.empty() ? nullptr : mesh->find(attribute);
            if (stream) {
                found = true;
                if (field.scalar != ScalarKind::Float)
                    throw std::runtime_error("the field '" + field.path + "' of " + elementText(buffer) +
                                             " takes the mesh attribute '" + attribute + "' and must be a float type");
                const uint32_t components = std::min(stream->components, field.componentCount());
                for (uint32_t v = 0; v < mesh->vertexCount; v++)
                    for (uint32_t c = 0; c < components; c++)
                        put(out.bytes, (size_t)(first + v) * buffer.stride + componentOffset(field, c), field.scalar,
                            stream->data[(size_t)v * stream->components + c]);
            }
            first += mesh->vertexCount;
        }
        if (!found)
            throw std::runtime_error("the field '" + field.path + "' of " + elementText(buffer) + " " +
                                     (attribute.empty() ? "could not be matched to a mesh attribute"
                                                        : "needs the mesh attribute '" + attribute + "', which the mesh does not have") +
                                     "; the mesh provides: " + (meshes.empty() ? std::string("nothing") : meshes[0]->streamNames()) +
                                     ". Map it in the project file: \"vertex\": {\"" + field.path + "\": \"<attribute>\"}");
    }
    return out;
}

} // namespace gpuspy
