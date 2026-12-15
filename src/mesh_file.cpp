// Loads meshes from .obj, .gltf and .glb files into the same named streams the
// built-in meshes have, filling in whatever the file does not provide.
#include "vecmath.h"
#include "mesh.h"

#include <cgltf.h>
#include <tiny_obj_loader.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace gpuspy {

namespace {

// One piece of geometry as read from a file. A stream that the file does not
// have is left empty.
struct Part {
    std::vector<float> position; // 3 floats per vertex
    std::vector<float> normal;   // 3
    std::vector<float> uv;       // 2, (0,0) is the top-left of the image
    std::vector<float> uv1;      // 2
    std::vector<float> tangent;  // 4, w is the bitangent sign as in glTF
    std::vector<float> color;    // 4
    std::vector<uint32_t> indices;

    size_t count() const { return position.size() / 3; }
    Vec3 pos(size_t i) const { return {position[i * 3], position[i * 3 + 1], position[i * 3 + 2]}; }
    Vec3 nrm(size_t i) const { return {normal[i * 3], normal[i * 3 + 1], normal[i * 3 + 2]}; }
};

// Smooth normals: every vertex gets the area-weighted average of its faces.
void computeNormals(Part& p) {
    std::vector<Vec3> sum(p.count());
    for (size_t i = 0; i + 2 < p.indices.size(); i += 3) {
        uint32_t a = p.indices[i], b = p.indices[i + 1], c = p.indices[i + 2];
        Vec3 face = cross(p.pos(b) - p.pos(a), p.pos(c) - p.pos(a));
        sum[a] = sum[a] + face, sum[b] = sum[b] + face, sum[c] = sum[c] + face;
    }
    p.normal.resize(p.count() * 3);
    for (size_t i = 0; i < p.count(); i++) {
        Vec3 n = normalize(sum[i]);
        if (dot(n, n) == 0) n = {0, 0, 1};
        p.normal[i * 3] = n.x, p.normal[i * 3 + 1] = n.y, p.normal[i * 3 + 2] = n.z;
    }
}

// Tangents from the first uv set, following glTF: the tangent points along
// increasing u, and cross(normal, tangent) * w points up in the texture image.
void computeTangents(Part& p) {
    std::vector<Vec3> tan(p.count()), bitan(p.count());
    for (size_t i = 0; i + 2 < p.indices.size(); i += 3) {
        uint32_t ia = p.indices[i], ib = p.indices[i + 1], ic = p.indices[i + 2];
        Vec3 e1 = p.pos(ib) - p.pos(ia), e2 = p.pos(ic) - p.pos(ia);
        float du1 = p.uv[ib * 2] - p.uv[ia * 2], du2 = p.uv[ic * 2] - p.uv[ia * 2];
        // v runs down the image, so "up" is decreasing v.
        float dv1 = -(p.uv[ib * 2 + 1] - p.uv[ia * 2 + 1]), dv2 = -(p.uv[ic * 2 + 1] - p.uv[ia * 2 + 1]);
        float det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) < 1e-20f) continue;
        Vec3 t = (e1 * dv2 - e2 * dv1) * (1.0f / det);
        Vec3 b = (e2 * du1 - e1 * du2) * (1.0f / det);
        for (uint32_t v : {ia, ib, ic}) tan[v] = tan[v] + t, bitan[v] = bitan[v] + b;
    }
    p.tangent.resize(p.count() * 4);
    for (size_t i = 0; i < p.count(); i++) {
        Vec3 n = p.nrm(i);
        Vec3 t = tan[i] - n * dot(n, tan[i]);
        float w = 1;
        if (dot(t, t) < 1e-20f) {
            // No usable uvs here: any direction at a right angle to the normal.
            t = cross(std::abs(n.y) < 0.99f ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, n);
        } else if (dot(cross(n, t), bitan[i]) < 0) {
            w = -1;
        }
        t = normalize(t);
        p.tangent[i * 4] = t.x, p.tangent[i * 4 + 1] = t.y, p.tangent[i * 4 + 2] = t.z, p.tangent[i * 4 + 3] = w;
    }
}

// Collects parts into one mesh and remembers what had to be made up.
struct Assembler {
    Part all;
    bool anyUv1 = false;
    bool madeNormals = false, madeTangents = false, noUvs = false;

    void add(Part&& p) {
        if (p.indices.empty() || p.count() == 0) return;
        const size_t n = p.count();
        if (p.normal.empty()) computeNormals(p), madeNormals = true;
        if (p.uv.empty()) p.uv.assign(n * 2, 0.0f), noUvs = true;
        if (p.tangent.empty()) computeTangents(p), madeTangents = true;
        if (p.color.empty()) p.color.assign(n * 4, 1.0f);
        if (p.uv1.empty()) p.uv1.assign(n * 2, 0.0f);
        else anyUv1 = true;

        const uint32_t base = (uint32_t)all.count();
        auto append = [](std::vector<float>& to, const std::vector<float>& from) {
            to.insert(to.end(), from.begin(), from.end());
        };
        append(all.position, p.position);
        append(all.normal, p.normal);
        append(all.uv, p.uv);
        append(all.uv1, p.uv1);
        append(all.tangent, p.tangent);
        append(all.color, p.color);
        for (uint32_t i : p.indices) all.indices.push_back(base + i);
    }

    MeshData finish(const std::string& file) {
        if (all.indices.empty()) throw std::runtime_error("mesh '" + file + "' contains no triangles");
        MeshData m;
        m.vertexCount = (uint32_t)all.count();
        m.streams.push_back({"position", 3, std::move(all.position)});
        m.streams.push_back({"normal", 3, std::move(all.normal)});
        m.streams.push_back({"uv", 2, std::move(all.uv)});
        if (anyUv1) m.streams.push_back({"uv1", 2, std::move(all.uv1)});
        m.streams.push_back({"tangent", 4, std::move(all.tangent)});
        m.streams.push_back({"color", 4, std::move(all.color)});
        m.indices = std::move(all.indices);
        if (madeNormals) m.notes.push_back("the file has no normals (for some or all of it); smooth normals were computed");
        if (noUvs) m.notes.push_back("the file has no uvs (for some or all of it); uv is 0 there");
        if (madeTangents)
            m.notes.push_back(noUvs ? "the file has no tangents; without uvs they are arbitrary directions at a right angle to the normal"
                                    : "the file has no tangents (for some or all of it); they were computed from the uvs");
        return m;
    }
};

// ---- glTF --------------------------------------------------------------------

const char* reason(cgltf_result r) {
    switch (r) {
    case cgltf_result_file_not_found: return "file not found";
    case cgltf_result_io_error: return "cannot read the file";
    case cgltf_result_invalid_json: return "not valid JSON";
    case cgltf_result_unknown_format: return "not a glTF file";
    case cgltf_result_legacy_gltf: return "glTF 1.0 is not supported; convert it to glTF 2.0";
    case cgltf_result_data_too_short: return "the file is cut short";
    case cgltf_result_out_of_memory: return "out of memory";
    default: return "not a valid glTF file";
    }
}

// Reads an accessor as `want` floats per element; components the file does
// not have are set to `fill`.
std::vector<float> readFloats(const cgltf_accessor* a, uint32_t want, float fill, const std::string& file) {
    const size_t have = cgltf_num_components(a->type);
    std::vector<float> raw(a->count * have);
    if (!raw.empty() && cgltf_accessor_unpack_floats(a, raw.data(), raw.size()) == 0)
        throw std::runtime_error("mesh '" + file + "': cannot read its vertex data (compressed "
                                 "buffers are not supported)");
    if (have == want) return raw;
    std::vector<float> out(a->count * want, fill);
    for (size_t i = 0; i < a->count; i++)
        for (size_t c = 0; c < std::min<size_t>(have, want); c++) out[i * want + c] = raw[i * have + c];
    return out;
}

MeshData loadGltf(const std::string& file) {
    cgltf_options options{};
    cgltf_data* parsed = nullptr;
    cgltf_result r = cgltf_parse_file(&options, file.c_str(), &parsed);
    if (r != cgltf_result_success)
        throw std::runtime_error("cannot load mesh '" + file + "' (" + reason(r) + ")");
    std::unique_ptr<cgltf_data, void (*)(cgltf_data*)> data(parsed, cgltf_free);
    r = cgltf_load_buffers(&options, data.get(), file.c_str());
    if (r != cgltf_result_success)
        throw std::runtime_error("cannot load the buffers of mesh '" + file + "' (" + reason(r) + ")");
    if (cgltf_validate(data.get()) != cgltf_result_success)
        throw std::runtime_error("mesh '" + file + "' is not a valid glTF file");

    Assembler assembler;
    size_t skipped = 0;

    // `m` is the node's world matrix, column-major as glTF stores it.
    auto addMesh = [&](const cgltf_mesh& mesh, const float* m) {
        Vec3 r0{m[0], m[4], m[8]}, r1{m[1], m[5], m[9]}, r2{m[2], m[6], m[10]}; // rows of the 3x3 part
        const float det = dot(r0, cross(r1, r2));
        const float flip = det < 0 ? -1.0f : 1.0f; // a mirroring transform
        // Normals are transformed by the inverse transpose.
        Vec3 n0 = cross(r1, r2) * flip, n1 = cross(r2, r0) * flip, n2 = cross(r0, r1) * flip;

        for (cgltf_size pi = 0; pi < mesh.primitives_count; pi++) {
            const cgltf_primitive& prim = mesh.primitives[pi];
            if (prim.has_draco_mesh_compression)
                throw std::runtime_error("mesh '" + file + "' uses Draco compression, which is not supported");
            if (prim.type != cgltf_primitive_type_triangles) {
                skipped++;
                continue;
            }
            const cgltf_accessor *position = nullptr, *normal = nullptr, *tangent = nullptr;
            const cgltf_accessor *uv = nullptr, *uv1 = nullptr, *color = nullptr;
            for (cgltf_size ai = 0; ai < prim.attributes_count; ai++) {
                const cgltf_attribute& attr = prim.attributes[ai];
                if (attr.type == cgltf_attribute_type_position) position = attr.data;
                else if (attr.type == cgltf_attribute_type_normal) normal = attr.data;
                else if (attr.type == cgltf_attribute_type_tangent) tangent = attr.data;
                else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) uv = attr.data;
                else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 1) uv1 = attr.data;
                else if (attr.type == cgltf_attribute_type_color && attr.index == 0) color = attr.data;
            }
            if (!position || position->count == 0) continue;

            Part p;
            p.position = readFloats(position, 3, 0, file);
            if (normal) p.normal = readFloats(normal, 3, 0, file);
            if (tangent) p.tangent = readFloats(tangent, 4, 1, file);
            if (uv) p.uv = readFloats(uv, 2, 0, file);
            if (uv1) p.uv1 = readFloats(uv1, 2, 0, file);
            if (color) p.color = readFloats(color, 4, 1, file);
            const size_t n = p.count();
            for (auto* stream : {&p.normal, &p.tangent, &p.uv, &p.uv1, &p.color})
                if (!stream->empty() && stream->size() / (stream == &p.normal ? 3 : stream == &p.uv || stream == &p.uv1 ? 2 : 4) != n)
                    throw std::runtime_error("mesh '" + file + "': vertex attributes have different lengths");

            if (prim.indices) {
                p.indices.resize(prim.indices->count);
                for (cgltf_size i = 0; i < prim.indices->count; i++) {
                    cgltf_size index = cgltf_accessor_read_index(prim.indices, i);
                    if (index >= n) throw std::runtime_error("mesh '" + file + "': an index points past the last vertex");
                    p.indices[i] = (uint32_t)index;
                }
            } else {
                p.indices.resize(n);
                for (size_t i = 0; i < n; i++) p.indices[i] = (uint32_t)i;
            }
            p.indices.resize(p.indices.size() / 3 * 3);

            // Into world space.
            for (size_t i = 0; i < n; i++) {
                float* v = &p.position[i * 3];
                Vec3 q{v[0], v[1], v[2]};
                v[0] = dot(r0, q) + m[12], v[1] = dot(r1, q) + m[13], v[2] = dot(r2, q) + m[14];
                if (!p.normal.empty()) {
                    float* nv = &p.normal[i * 3];
                    Vec3 nq{nv[0], nv[1], nv[2]};
                    Vec3 out = normalize(Vec3{dot(n0, nq), dot(n1, nq), dot(n2, nq)});
                    nv[0] = out.x, nv[1] = out.y, nv[2] = out.z;
                }
                if (!p.tangent.empty()) {
                    float* tv = &p.tangent[i * 4];
                    Vec3 tq{tv[0], tv[1], tv[2]};
                    Vec3 out = normalize(Vec3{dot(r0, tq), dot(r1, tq), dot(r2, tq)});
                    tv[0] = out.x, tv[1] = out.y, tv[2] = out.z, tv[3] *= flip;
                }
            }
            if (det < 0) // mirrored: keep the front faces counter-clockwise
                for (size_t i = 0; i + 2 < p.indices.size(); i += 3) std::swap(p.indices[i + 1], p.indices[i + 2]);

            assembler.add(std::move(p));
        }
    };

    std::function<void(const cgltf_node&)> visit = [&](const cgltf_node& node) {
        if (node.mesh) {
            float world[16];
            cgltf_node_transform_world(&node, world);
            addMesh(*node.mesh, world);
        }
        for (cgltf_size i = 0; i < node.children_count; i++) visit(*node.children[i]);
    };
    const cgltf_scene* scene = data->scene ? data->scene : (data->scenes_count ? &data->scenes[0] : nullptr);
    if (scene) {
        for (cgltf_size i = 0; i < scene->nodes_count; i++) visit(*scene->nodes[i]);
    } else {
        for (cgltf_size i = 0; i < data->nodes_count; i++)
            if (!data->nodes[i].parent) visit(data->nodes[i]);
    }
    if (assembler.all.indices.empty()) {
        // No scene places a mesh: take every mesh as it is.
        const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        for (cgltf_size i = 0; i < data->meshes_count; i++) addMesh(data->meshes[i], identity);
    }

    MeshData mesh = assembler.finish(file);
    if (skipped)
        mesh.notes.push_back(std::to_string(skipped) + " part(s) made of points, lines, strips or fans were skipped");
    if (data->skins_count || data->animations_count)
        mesh.notes.push_back("skinning and animation are ignored; the mesh is in its rest pose");
    return mesh;
}

// ---- OBJ ---------------------------------------------------------------------

MeshData loadObj(const std::string& file) {
    tinyobj::ObjReaderConfig config; // polygons are split into triangles
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(file, config)) {
        std::string why = reader.Error();
        while (!why.empty() && (why.back() == '\n' || why.back() == '\r')) why.pop_back();
        throw std::runtime_error("cannot load mesh '" + file + "' (" +
                                 (why.empty() ? "cannot read the file" : why) + ")");
    }
    // Materials are not used, so warnings about .mtl files are of no interest.
    const tinyobj::attrib_t& attrib = reader.GetAttrib();
    const size_t positions = attrib.vertices.size() / 3;
    const size_t uvs = attrib.texcoords.size() / 2;
    const size_t normals = attrib.normals.size() / 3;
    const bool haveColors = attrib.colors.size() == attrib.vertices.size();

    // An OBJ corner names its position, uv and normal separately; every
    // distinct combination becomes one vertex.
    Part p;
    std::map<std::tuple<int, int, int>, uint32_t> seen;
    std::vector<float> normal;
    bool missingNormal = false, anyUv = false;
    for (const tinyobj::shape_t& shape : reader.GetShapes()) {
        for (const tinyobj::index_t& corner : shape.mesh.indices) {
            const int v = corner.vertex_index, vt = corner.texcoord_index, vn = corner.normal_index;
            if (v < 0 || (size_t)v >= positions || (vt >= 0 && (size_t)vt >= uvs) ||
                (vn >= 0 && (size_t)vn >= normals))
                throw std::runtime_error("mesh '" + file + "': a face refers to a vertex, texture "
                                         "coordinate or normal that does not exist");
            auto [it, isNew] = seen.try_emplace({v, vt, vn}, (uint32_t)p.count());
            if (isNew) {
                const float* at = &attrib.vertices[(size_t)v * 3];
                p.position.insert(p.position.end(), at, at + 3);
                if (haveColors) {
                    const float* c = &attrib.colors[(size_t)v * 3];
                    p.color.insert(p.color.end(), {c[0], c[1], c[2], 1.0f});
                }
                if (vt >= 0) {
                    // OBJ has v = 0 at the bottom of the image.
                    p.uv.insert(p.uv.end(), {attrib.texcoords[(size_t)vt * 2], 1.0f - attrib.texcoords[(size_t)vt * 2 + 1]});
                    anyUv = true;
                } else {
                    p.uv.insert(p.uv.end(), {0.0f, 0.0f});
                }
                if (vn >= 0) {
                    const float* n = &attrib.normals[(size_t)vn * 3];
                    normal.insert(normal.end(), n, n + 3);
                } else {
                    normal.insert(normal.end(), {0.0f, 0.0f, 0.0f});
                    missingNormal = true;
                }
            }
            p.indices.push_back(it->second);
        }
    }
    p.indices.resize(p.indices.size() / 3 * 3);
    if (!missingNormal) p.normal = std::move(normal);
    if (!anyUv) p.uv.clear();

    Assembler assembler;
    assembler.add(std::move(p));
    return assembler.finish(file);
}

std::string lowerExtension(const std::string& name) {
    std::string ext = std::filesystem::path(name).extension().string();
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext;
}

} // namespace

bool isMeshFile(const std::string& name) {
    std::string ext = lowerExtension(name);
    return ext == ".obj" || ext == ".gltf" || ext == ".glb";
}

MeshData loadMesh(const std::string& file) {
    if (!std::filesystem::exists(file))
        throw std::runtime_error("cannot load mesh '" + file + "' (file not found)");
    return lowerExtension(file) == ".obj" ? loadObj(file) : loadGltf(file);
}

float fitToUnitSphere(MeshData& mesh) {
    MeshStream* position = nullptr;
    for (auto& s : mesh.streams)
        if (s.name == "position") position = &s;
    if (!position || position->data.empty()) return 1;
    std::vector<float>& p = position->data;

    float lo[3] = {p[0], p[1], p[2]}, hi[3] = {p[0], p[1], p[2]};
    for (size_t i = 0; i < p.size(); i += 3)
        for (int c = 0; c < 3; c++) lo[c] = std::min(lo[c], p[i + c]), hi[c] = std::max(hi[c], p[i + c]);
    float center[3] = {(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2};
    float radius = 0;
    for (size_t i = 0; i < p.size(); i += 3) {
        Vec3 d{p[i] - center[0], p[i + 1] - center[1], p[i + 2] - center[2]};
        radius = std::max(radius, std::sqrt(dot(d, d)));
    }
    if (radius <= 0) return 1;
    for (size_t i = 0; i < p.size(); i += 3)
        for (int c = 0; c < 3; c++) p[i + c] = (p[i + c] - center[c]) / radius;
    return 1 / radius;
}

} // namespace gpuspy
