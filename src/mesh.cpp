#include "mesh.h"

#include <cmath>

#include "vecmath.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace gpuspy {

const MeshStream* MeshData::find(const std::string& name) const {
    for (auto& s : streams)
        if (s.name == name) return &s;
    return nullptr;
}

std::string MeshData::streamNames() const {
    std::string out;
    for (auto& s : streams) out += (out.empty() ? "" : ", ") + s.name;
    return out;
}

namespace {

struct Builder {
    std::vector<float> position, normal, uv, tangent;
    std::vector<uint32_t> indices;

    uint32_t add(Vec3 p, Vec3 n, float u, float v, Vec3 t) {
        position.insert(position.end(), {p.x, p.y, p.z});
        normal.insert(normal.end(), {n.x, n.y, n.z});
        uv.insert(uv.end(), {u, v});
        tangent.insert(tangent.end(), {t.x, t.y, t.z, 1.0f});
        return (uint32_t)(position.size() / 3 - 1);
    }

    Vec3 pos(uint32_t i) const { return {position[i * 3], position[i * 3 + 1], position[i * 3 + 2]}; }
    Vec3 nrm(uint32_t i) const { return {normal[i * 3], normal[i * 3 + 1], normal[i * 3 + 2]}; }

    // Adds a triangle, ordered so it is counter-clockwise when seen from the
    // side its vertex normals point to.
    void triangle(uint32_t a, uint32_t b, uint32_t c) {
        Vec3 face = cross(pos(b) - pos(a), pos(c) - pos(a));
        if (dot(face, nrm(a) + nrm(b) + nrm(c)) < 0) std::swap(b, c);
        indices.insert(indices.end(), {a, b, c});
    }

    MeshData finish() {
        MeshData m;
        m.vertexCount = (uint32_t)(position.size() / 3);
        m.streams.push_back({"position", 3, position});
        m.streams.push_back({"normal", 3, normal});
        m.streams.push_back({"uv", 2, uv});
        m.streams.push_back({"tangent", 4, tangent});
        m.streams.push_back({"color", 4, std::vector<float>(m.vertexCount * 4, 1.0f)});
        m.indices = indices;
        return m;
    }
};

// What the shape is made with, its own values filled in where none are given.
struct Resolved {
    uint32_t segments[3];
    uint32_t axes; // how many of size and segments the shape has
};

Resolved resolve(const MeshShape& s) {
    Resolved r{{1, 1, 1}, 0};
    if (s.shape == "sphere") r = {{64, 32, 1}, 2};
    else if (s.shape == "cube") r.axes = 3;
    else if (s.shape == "plane" || s.shape == "quad") r.axes = 2;
    for (uint32_t i = 0; i < r.axes; i++)
        if (s.segments[i]) r.segments[i] = s.segments[i];
    return r;
}

MeshData sphere(const MeshShape& shape, const Resolved& made) {
    const int slices = (int)made.segments[0], stacks = (int)made.segments[1];
    const float pi = 3.14159265358979f;
    Builder b;
    for (int y = 0; y <= stacks; y++) {
        float v = (float)y / stacks;
        float polar = v * pi;
        for (int x = 0; x <= slices; x++) {
            float u = (float)x / slices;
            float around = u * 2 * pi;
            // u runs to the right when the sphere is seen from outside, so a
            // texture is not mirrored; u = 0 faces +Z.
            Vec3 n{std::sin(polar) * std::sin(around), std::cos(polar), std::sin(polar) * std::cos(around)};
            Vec3 t{std::cos(around), 0, -std::sin(around)};
            b.add(n * shape.radius, n, u * shape.uvScale[0], v * shape.uvScale[1], t);
        }
    }
    for (int y = 0; y < stacks; y++)
        for (int x = 0; x < slices; x++) {
            uint32_t i0 = y * (slices + 1) + x, i1 = i0 + 1;
            uint32_t i2 = i0 + slices + 1, i3 = i2 + 1;
            if (y != 0) b.triangle(i0, i1, i2);          // skip degenerate triangles at the poles
            if (y != stacks - 1) b.triangle(i1, i3, i2);
        }
    return b.finish();
}

// A flat grid around `centre`: `right` and `up` reach from there to the middle
// of its right and top edge. uv (0,0) is the top-left corner.
void grid(Builder& b, const MeshShape& shape, Vec3 centre, Vec3 right, Vec3 up, uint32_t across, uint32_t down) {
    const Vec3 n = normalize(cross(right, up));
    const Vec3 t = normalize(right);
    const uint32_t first = (uint32_t)(b.position.size() / 3);
    for (uint32_t y = 0; y <= down; y++)
        for (uint32_t x = 0; x <= across; x++) {
            // The corners are set rather than computed, so that they are exact.
            const float u = x == across ? 1.0f : (float)x / (float)across;
            const float v = y == down ? 1.0f : (float)y / (float)down;
            b.add(centre + right * (u * 2 - 1) + up * (1 - v * 2), n, u * shape.uvScale[0], v * shape.uvScale[1], t);
        }
    for (uint32_t y = 0; y < down; y++)
        for (uint32_t x = 0; x < across; x++) {
            const uint32_t i0 = first + y * (across + 1) + x, i1 = i0 + 1;
            const uint32_t i3 = i0 + across + 1, i2 = i3 + 1;
            b.triangle(i0, i1, i2);
            b.triangle(i0, i2, i3);
        }
}

MeshData cube(const MeshShape& shape, const Resolved& made) {
    const float x = shape.size[0] / 2, y = shape.size[1] / 2, z = shape.size[2] / 2;
    const uint32_t* n = made.segments;
    Builder b;
    grid(b, shape, {0, 0, z}, {x, 0, 0}, {0, y, 0}, n[0], n[1]);
    grid(b, shape, {0, 0, -z}, {-x, 0, 0}, {0, y, 0}, n[0], n[1]);
    grid(b, shape, {x, 0, 0}, {0, 0, -z}, {0, y, 0}, n[2], n[1]);
    grid(b, shape, {-x, 0, 0}, {0, 0, z}, {0, y, 0}, n[2], n[1]);
    grid(b, shape, {0, y, 0}, {x, 0, 0}, {0, 0, -z}, n[0], n[2]);
    grid(b, shape, {0, -y, 0}, {x, 0, 0}, {0, 0, z}, n[0], n[2]);
    return b.finish();
}

// Lying on the ground it faces up, standing it faces +Z.
MeshData flat(const MeshShape& shape, const Resolved& made, bool standing) {
    Builder b;
    const Vec3 up = standing ? Vec3{0, shape.size[1] / 2, 0} : Vec3{0, 0, -shape.size[1] / 2};
    grid(b, shape, {0, 0, 0}, {shape.size[0] / 2, 0, 0}, up, made.segments[0], made.segments[1]);
    return b.finish();
}

// One triangle covering the whole target. Positions are already in Vulkan clip
// space (Y down), so uv (0,0) is the top-left pixel.
MeshData fullscreen() {
    Builder b;
    Vec3 n{0, 0, 1};
    b.add({-1, -1, 0}, n, 0, 0, {1, 0, 0});
    b.add({-1, 3, 0}, n, 0, 2, {1, 0, 0});
    b.add({3, -1, 0}, n, 2, 0, {1, 0, 0});
    b.indices = {0, 1, 2};
    return b.finish();
}

std::string simplified(const std::string& s) {
    std::string out;
    for (char c : s)
        if (std::isalnum((unsigned char)c)) out += (char)std::tolower((unsigned char)c);
    return out;
}

} // namespace

const std::vector<std::string>& shapeNames() {
    static const std::vector<std::string> names = {"sphere", "cube", "plane", "quad", "fullscreen"};
    return names;
}

namespace {

std::string plain(float v) {
    char text[32];
    snprintf(text, sizeof text, "%g", v);
    return text;
}

} // namespace

std::string MeshShape::describe() const {
    const MeshShape standard;
    const Resolved made = resolve(*this);
    std::string out = shape;
    if (shape == "sphere") {
        if (radius != standard.radius) out += " of radius " + plain(radius);
    } else {
        bool sized = false;
        for (uint32_t i = 0; i < made.axes; i++) sized = sized || size[i] != standard.size[i];
        for (uint32_t i = 0; sized && i < made.axes; i++) out += (i ? "x" : " ") + plain(size[i]);
    }
    bool divided = false;
    for (uint32_t i = 0; i < made.axes; i++) divided = divided || segments[i] != 0;
    if (divided) {
        for (uint32_t i = 0; i < made.axes; i++) out += (i ? "x" : " in ") + std::to_string(made.segments[i]);
        out += " segments";
    }
    if (uvScale[0] != 1 || uvScale[1] != 1) out += ", uv times " + plain(uvScale[0]) + "x" + plain(uvScale[1]);
    return out;
}

MeshData makeMesh(const MeshShape& shape) {
    const Resolved made = resolve(shape);
    const uint32_t* n = made.segments;
    uint64_t vertices = 3;
    if (shape.shape == "sphere" || shape.shape == "plane" || shape.shape == "quad")
        vertices = (uint64_t)(n[0] + 1) * (n[1] + 1);
    else if (shape.shape == "cube")
        vertices = 2 * ((uint64_t)(n[0] + 1) * (n[1] + 1) + (uint64_t)(n[2] + 1) * (n[1] + 1) +
                        (uint64_t)(n[0] + 1) * (n[2] + 1));
    if (vertices > kMaxShapeVertices)
        throw std::runtime_error("the mesh '" + shape.describe() + "' would have " + std::to_string(vertices) +
                                 " vertices; the most a built-in shape can have is " +
                                 std::to_string(kMaxShapeVertices));
    if (shape.shape == "sphere") return sphere(shape, made);
    if (shape.shape == "cube") return cube(shape, made);
    if (shape.shape == "plane") return flat(shape, made, false);
    if (shape.shape == "quad") return flat(shape, made, true);
    if (shape.shape == "fullscreen") return fullscreen();
    throw std::runtime_error("unknown mesh '" + shape.shape + "' (use sphere, cube, plane, quad, fullscreen, "
                             "or a .obj, .gltf or .glb file)");
}

Meshlets buildMeshlets(const MeshData& mesh, uint32_t maxVertices, uint32_t maxTriangles) {
    maxVertices = std::min(std::max(maxVertices, 3u), 256u);
    maxTriangles = std::max(maxTriangles, 1u);
    Meshlets out;
    const MeshStream* position = mesh.find("position");
    // Where a vertex of the mesh is in the meshlet being filled, if it is.
    std::vector<uint32_t> place(mesh.vertexCount, 0), owner(mesh.vertexCount, UINT32_MAX);
    uint32_t firstVertex = 0, firstTriangle = 0, current = 0;
    auto finish = [&]() {
        const uint32_t vertices = (uint32_t)out.vertices.size() - firstVertex;
        const uint32_t triangles = (uint32_t)out.triangles.size() - firstTriangle;
        if (triangles == 0) return;
        // A sphere around its vertices: about their middle, out to the farthest.
        double centre[3] = {0, 0, 0}, radius = 0;
        if (position) {
            auto at = [&](uint32_t v, uint32_t axis) {
                const uint32_t index = out.vertices[firstVertex + v];
                return axis < position->components ? (double)position->data[(size_t)index * position->components + axis] : 0.0;
            };
            for (uint32_t v = 0; v < vertices; v++)
                for (uint32_t axis = 0; axis < 3; axis++) centre[axis] += at(v, axis) / vertices;
            for (uint32_t v = 0; v < vertices; v++) {
                double distance = 0;
                for (uint32_t axis = 0; axis < 3; axis++) distance += (at(v, axis) - centre[axis]) * (at(v, axis) - centre[axis]);
                radius = std::max(radius, std::sqrt(distance));
            }
        }
        for (double number : {(double)firstVertex, (double)vertices, (double)firstTriangle, (double)triangles,
                              centre[0], centre[1], centre[2], radius})
            out.ranges.push_back(number);
        firstVertex = (uint32_t)out.vertices.size();
        firstTriangle = (uint32_t)out.triangles.size();
        current++;
    };
    // Triangles that are near each other should end up together, whatever
    // order the mesh has them in: they are taken along a curve that winds
    // through space without long jumps (by the Morton code of their middles).
    const size_t triangleCount = mesh.indices.size() / 3;
    std::vector<uint32_t> order(triangleCount);
    for (size_t i = 0; i < triangleCount; i++) order[i] = (uint32_t)i;
    if (position && position->components >= 1 && mesh.vertexCount > 0) {
        float low[3] = {0, 0, 0}, high[3] = {0, 0, 0};
        const uint32_t axes = std::min(position->components, 3u);
        for (uint32_t axis = 0; axis < axes; axis++) {
            low[axis] = high[axis] = position->data[axis];
            for (uint32_t v = 0; v < mesh.vertexCount; v++) {
                const float value = position->data[(size_t)v * position->components + axis];
                low[axis] = std::min(low[axis], value);
                high[axis] = std::max(high[axis], value);
            }
        }
        auto spread = [](uint32_t bits) { // ten bits, two zeros after each
            bits &= 0x3ff;
            bits = (bits | (bits << 16)) & 0x030000ff;
            bits = (bits | (bits << 8)) & 0x0300f00f;
            bits = (bits | (bits << 4)) & 0x030c30c3;
            return (bits | (bits << 2)) & 0x09249249;
        };
        std::vector<uint32_t> code(triangleCount, 0);
        for (size_t t = 0; t < triangleCount; t++)
            for (uint32_t axis = 0; axis < axes; axis++) {
                float middle = 0;
                for (int corner = 0; corner < 3; corner++)
                    middle += position->data[(size_t)mesh.indices[t * 3 + corner] * position->components + axis] / 3;
                const float extent = high[axis] - low[axis];
                const float along = extent > 0 ? (middle - low[axis]) / extent : 0;
                code[t] |= spread((uint32_t)std::min(std::max(along * 1023.0f, 0.0f), 1023.0f)) << axis;
            }
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return code[a] < code[b]; });
    }
    // The curve does jump now and then. A meshlet that would reach much
    // farther than one of its number of triangles should is ended early.
    auto corner = [&](uint32_t vertex, uint32_t axis) {
        return position && axis < position->components ? position->data[(size_t)vertex * position->components + axis] : 0.0f;
    };
    double area = 0;
    for (size_t t = 0; t < triangleCount; t++) {
        Vec3 p[3];
        for (int i = 0; i < 3; i++)
            p[i] = {corner(mesh.indices[t * 3 + i], 0), corner(mesh.indices[t * 3 + i], 1), corner(mesh.indices[t * 3 + i], 2)};
        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
        area += 0.5 * std::sqrt(dot(n, n));
    }
    const double perMeshlet = triangleCount ? area / triangleCount * std::min(maxTriangles, maxVertices * 3 / 2) : 0;
    const float reach = 2.0f * (float)std::sqrt(perMeshlet);
    float low[3] = {0, 0, 0}, high[3] = {0, 0, 0};
    for (uint32_t triangle : order) {
        const size_t t = (size_t)triangle * 3;
        const uint32_t corners[3] = {mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]};
        const bool empty = out.triangles.size() == firstTriangle;
        float wouldLow[3], wouldHigh[3], diagonal = 0;
        for (uint32_t axis = 0; axis < 3; axis++) {
            wouldLow[axis] = empty ? corner(corners[0], axis) : low[axis];
            wouldHigh[axis] = empty ? corner(corners[0], axis) : high[axis];
            for (int i = 0; i < 3; i++) {
                wouldLow[axis] = std::min(wouldLow[axis], corner(corners[i], axis));
                wouldHigh[axis] = std::max(wouldHigh[axis], corner(corners[i], axis));
            }
            diagonal += (wouldHigh[axis] - wouldLow[axis]) * (wouldHigh[axis] - wouldLow[axis]);
        }
        if (!empty && reach > 0 && std::sqrt(diagonal) > reach) {
            finish();
            for (uint32_t axis = 0; axis < 3; axis++) {
                wouldLow[axis] = wouldHigh[axis] = corner(corners[0], axis);
                for (int i = 1; i < 3; i++) {
                    wouldLow[axis] = std::min(wouldLow[axis], corner(corners[i], axis));
                    wouldHigh[axis] = std::max(wouldHigh[axis], corner(corners[i], axis));
                }
            }
        }
        uint32_t fresh = 0;
        for (int i = 0; i < 3; i++) {
            bool seen = owner[corners[i]] == current;
            for (int j = 0; j < i; j++) seen = seen || corners[j] == corners[i];
            fresh += !seen;
        }
        if ((uint32_t)out.vertices.size() - firstVertex + fresh > maxVertices ||
            (uint32_t)out.triangles.size() - firstTriangle + 1 > maxTriangles) {
            finish();
            // It starts over with this triangle alone.
            for (uint32_t axis = 0; axis < 3; axis++) {
                wouldLow[axis] = wouldHigh[axis] = corner(corners[0], axis);
                for (int i = 1; i < 3; i++) {
                    wouldLow[axis] = std::min(wouldLow[axis], corner(corners[i], axis));
                    wouldHigh[axis] = std::max(wouldHigh[axis], corner(corners[i], axis));
                }
            }
        }
        for (uint32_t axis = 0; axis < 3; axis++) low[axis] = wouldLow[axis], high[axis] = wouldHigh[axis];
        uint32_t packed = 0;
        for (int i = 0; i < 3; i++) {
            if (owner[corners[i]] != current) {
                owner[corners[i]] = current;
                place[corners[i]] = (uint32_t)out.vertices.size() - firstVertex;
                out.vertices.push_back(corners[i]);
            }
            packed |= place[corners[i]] << (8 * i);
        }
        out.triangles.push_back(packed);
    }
    finish();
    return out;
}

std::string guessStream(const std::string& fieldName, const std::string& semantic,
                        uint32_t semanticIndex) {
    static const std::map<std::string, std::string> aliases = {
        {"position", "position"}, {"pos", "position"}, {"positionos", "position"},
        {"inposition", "position"}, {"inpos", "position"}, {"aposition", "position"},
        {"apos", "position"}, {"vertex", "position"}, {"position0", "position"},
        {"normal", "normal"}, {"nrm", "normal"}, {"norm", "normal"}, {"normalos", "normal"},
        {"innormal", "normal"}, {"anormal", "normal"}, {"normal0", "normal"},
        {"uv", "uv"}, {"uv0", "uv"}, {"texcoord", "uv"}, {"texcoord0", "uv"}, {"tex", "uv"},
        {"st", "uv"}, {"inuv", "uv"}, {"intexcoord", "uv"}, {"auv", "uv"}, {"atexcoord", "uv"},
        {"uv1", "uv1"}, {"texcoord1", "uv1"}, {"inuv1", "uv1"}, {"intexcoord1", "uv1"},
        {"tangent", "tangent"}, {"tangentos", "tangent"}, {"intangent", "tangent"},
        {"tangent0", "tangent"},
        {"color", "color"}, {"colour", "color"}, {"col", "color"}, {"color0", "color"},
        {"incolor", "color"}, {"acolor", "color"},
        {"object", "object"}, {"objectid", "object"}, {"objectindex", "object"}, {"inobject", "object"},
    };
    // TEXCOORD with index 1 is looked up as "texcoord1".
    std::string bySemantic = simplified(semantic);
    if (!bySemantic.empty() && semanticIndex > 0) bySemantic += std::to_string(semanticIndex);
    for (const std::string& key : {bySemantic, simplified(fieldName)}) {
        auto it = aliases.find(key);
        if (it != aliases.end()) return it->second;
    }
    return {};
}

} // namespace gpuspy
