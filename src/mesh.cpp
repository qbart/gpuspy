#include "mesh.h"

#include "vecmath.h"

#include <algorithm>
#include <cctype>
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

MeshData sphere() {
    const int slices = 64, stacks = 32;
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
            b.add(n, n, u, v, t);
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

void face(Builder& b, Vec3 n, Vec3 right, Vec3 up) {
    uint32_t i0 = b.add(n - right + up, n, 0, 0, right);
    uint32_t i1 = b.add(n + right + up, n, 1, 0, right);
    uint32_t i2 = b.add(n + right - up, n, 1, 1, right);
    uint32_t i3 = b.add(n - right - up, n, 0, 1, right);
    b.triangle(i0, i1, i2);
    b.triangle(i0, i2, i3);
}

MeshData cube() {
    Builder b;
    face(b, {0, 0, 1}, {1, 0, 0}, {0, 1, 0});
    face(b, {0, 0, -1}, {-1, 0, 0}, {0, 1, 0});
    face(b, {1, 0, 0}, {0, 0, -1}, {0, 1, 0});
    face(b, {-1, 0, 0}, {0, 0, 1}, {0, 1, 0});
    face(b, {0, 1, 0}, {1, 0, 0}, {0, 0, -1});
    face(b, {0, -1, 0}, {1, 0, 0}, {0, 0, 1});
    return b.finish();
}

MeshData quad() {
    Builder b;
    Vec3 n{0, 0, 1};
    uint32_t i0 = b.add({-1, 1, 0}, n, 0, 0, {1, 0, 0});
    uint32_t i1 = b.add({1, 1, 0}, n, 1, 0, {1, 0, 0});
    uint32_t i2 = b.add({1, -1, 0}, n, 1, 1, {1, 0, 0});
    uint32_t i3 = b.add({-1, -1, 0}, n, 0, 1, {1, 0, 0});
    b.triangle(i0, i1, i2);
    b.triangle(i0, i2, i3);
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

MeshData makeMesh(const std::string& name) {
    if (name == "sphere") return sphere();
    if (name == "cube") return cube();
    if (name == "quad") return quad();
    if (name == "fullscreen") return fullscreen();
    throw std::runtime_error("unknown mesh '" + name + "' (use sphere, cube, quad, fullscreen, "
                             "or a .obj, .gltf or .glb file)");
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
