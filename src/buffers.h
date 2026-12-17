// What goes into a StructuredBuffer of a shader: numbers laid out the way the
// shader declares one element.
#pragma once
#include "mesh.h"
#include "shader.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gpuspy {

struct BufferContents {
    std::vector<uint8_t> bytes;
    uint32_t count = 0; // elements
};

// Rows of `rowSize` numbers each, one row to an element, whose fields take
// the numbers in the order they are declared. An element can take fewer than
// a row has, down to `least` (0: all of them), which leaves the rest out;
// `what` names the rows in messages. Throws std::runtime_error when the two
// do not fit.
BufferContents packRows(const ShaderParam& buffer, const std::vector<double>& numbers, uint32_t rowSize,
                        const std::string& what, uint32_t least = 0);

// The vertices of meshes, one after the other. Each field of an element is
// matched to a mesh attribute the way a vertex input is: by `vertexMap`,
// else by its name. A mesh that lacks an attribute another one has gets
// zeros there. Throws when a field matches nothing.
BufferContents packVertices(const ShaderParam& buffer, const std::vector<const MeshData*>& meshes,
                            const std::map<std::string, std::string>& vertexMap);

} // namespace gpuspy
