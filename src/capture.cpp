#include "capture.h"

#include <json.hpp>
#include <stb_image_write.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>

using nlohmann::ordered_json;

namespace gpuspy {

const char* kindName(WatchKind kind) {
    switch (kind) {
    case WatchKind::Float: return "float";
    case WatchKind::Int: return "int";
    case WatchKind::Uint: return "uint";
    case WatchKind::Bool: return "bool";
    case WatchKind::Trigger: return "bool";
    default: return "unknown";
    }
}

std::string typeName(const WatchResult& watch) {
    if (watch.kind == WatchKind::None) return "-";
    std::string s = kindName(watch.kind);
    if (watch.components > 1) s += std::to_string(watch.components);
    return s;
}

WatchStats computeStats(const WatchResult& watch) {
    WatchStats s;
    const uint32_t n = watch.components;
    uint64_t finite[4] = {0, 0, 0, 0};
    double sum[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < watch.covered.size(); i++) {
        if (!watch.covered[i]) continue;
        s.covered++;
        if (watch.values[i * 4] != 0) s.fired++;
        for (uint32_t c = 0; c < n; c++) {
            float v = watch.values[i * 4 + c];
            if (std::isnan(v)) {
                s.nanCount++;
            } else if (std::isinf(v)) {
                s.infCount++;
            } else {
                if (finite[c] == 0) s.min[c] = s.max[c] = v;
                s.min[c] = std::min(s.min[c], v);
                s.max[c] = std::max(s.max[c], v);
                sum[c] += v;
                finite[c]++;
            }
        }
    }
    for (uint32_t c = 0; c < n; c++) {
        s.finite[c] = finite[c] > 0;
        if (finite[c]) s.mean[c] = sum[c] / (double)finite[c];
    }
    if (watch.kind != WatchKind::Trigger) s.fired = 0;
    return s;
}

namespace {

const char* kWatchPrefix = "watch_";
const char* kTriggerPrefix = "trigger_";
const char* kShapePrefix = "shape_";

// File name for a watch, without extension. It does not contain the line
// number, so the file keeps its name while the shader is edited around it.
std::string fileStem(const Watch& w) {
    std::string name;
    for (char c : w.name)
        name += (std::isalnum((unsigned char)c) || c == '.' || c == '-') ? c : '_';
    if (name.size() > 40) name.resize(40);
    return (w.trigger ? kTriggerPrefix : kWatchPrefix) + name;
}

// Files are written under a temporary name and renamed, so a viewer that
// reloads on change never reads a half-written file.
std::string temporary(const std::string& path) { return path + ".tmp"; }
void commit(const std::string& path) { std::filesystem::rename(temporary(path), path); }

uint8_t toByte(float v) {
    return (uint8_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f);
}

float linearToSrgb(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

void writePng(const std::string& path, uint32_t width, uint32_t height, const std::vector<uint8_t>& rgba) {
    if (!stbi_write_png(temporary(path).c_str(), (int)width, (int)height, 4, rgba.data(), (int)width * 4))
        throw std::runtime_error("cannot write '" + path + "'");
    commit(path);
}

// NumPy .npy, version 1.0: little-endian float32, shape (height, width, channels).
void writeNpy(const std::string& path, uint32_t width, uint32_t height, uint32_t channels,
              const std::vector<float>& data) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                         std::to_string(height) + ", " + std::to_string(width) + ", " +
                         std::to_string(channels) + "), }";
    while ((10 + header.size() + 1) % 64 != 0) header += ' ';
    header += '\n';
    std::ofstream out(temporary(path), std::ios::binary);
    if (!out) throw std::runtime_error("cannot write '" + path + "'");
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    uint16_t length = (uint16_t)header.size();
    out.write(magic, 8);
    out.write((const char*)&length, 2);
    out.write(header.data(), (std::streamsize)header.size());
    out.write((const char*)data.data(), (std::streamsize)(data.size() * sizeof(float)));
    out.close();
    commit(path);
}

// JSON has no NaN or infinity; non-finite numbers become strings.
ordered_json number(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    return v;
}

// One entry per component; null where the component had no finite value.
template <typename T> ordered_json numbers(const T* v, const bool* valid, uint32_t n) {
    ordered_json a = ordered_json::array();
    for (uint32_t i = 0; i < n; i++) a.push_back(valid[i] ? number(v[i]) : ordered_json(nullptr));
    return a;
}

bool startsWith(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

// Removes the files writeCapture puts into a directory; nothing else.
void clearCaptureFiles(const std::filesystem::path& directory) {
    std::error_code ignored;
    std::vector<std::filesystem::path> stale;
    for (auto& entry : std::filesystem::directory_iterator(directory, ignored)) {
        if (!entry.is_regular_file(ignored)) continue;
        std::string name = entry.path().filename().string();
        std::string ext = entry.path().extension().string();
        bool watchFile = (startsWith(name, kWatchPrefix) || startsWith(name, kTriggerPrefix) ||
                          startsWith(name, kShapePrefix)) &&
                         (ext == ".png" || ext == ".npy");
        if (watchFile || name == "color.png" || name == "color.npy" || name == "capture.json")
            stale.push_back(entry.path());
    }
    for (auto& path : stale) std::filesystem::remove(path, ignored);
}

} // namespace

void colorPixels(const Frame& frame, uint8_t* rgba) {
    const size_t pixels = (size_t)frame.width * frame.height;
    if (frame.colorFloat.empty()) {
        std::copy(frame.color.begin(), frame.color.end(), rgba);
        return;
    }
    for (size_t i = 0; i < pixels; i++) {
        for (int c = 0; c < 3; c++) rgba[i * 4 + c] = toByte(linearToSrgb(frame.colorFloat[i * 4 + c]));
        rgba[i * 4 + 3] = toByte(frame.colorFloat[i * 4 + 3]);
    }
}

void previewRange(const WatchResult& watch, const WatchStats& s, float range[2]) {
    float lo = 0, hi = 1;
    bool haveRange = false;
    for (uint32_t c = 0; c < std::min(watch.components, 3u); c++) {
        if (!s.finite[c]) continue;
        lo = haveRange ? std::min(lo, s.min[c]) : s.min[c];
        hi = haveRange ? std::max(hi, s.max[c]) : s.max[c];
        haveRange = true;
    }
    if (lo >= 0 && hi <= 1) lo = 0, hi = 1;
    if (hi <= lo) hi = lo + 1;
    range[0] = lo;
    range[1] = hi;
}

void previewPixels(const WatchResult& watch, const float range[2], uint8_t* rgba) {
    const uint32_t n = watch.components;
    const float lo = range[0], width = range[1] - range[0];
    for (size_t i = 0; i < watch.covered.size(); i++) {
        uint8_t* px = &rgba[i * 4];
        if (!watch.covered[i]) {
            px[0] = px[1] = px[2] = px[3] = 0;
            continue;
        }
        const float* v = &watch.values[i * 4];
        bool bad = false;
        for (uint32_t c = 0; c < n; c++) bad = bad || !std::isfinite(v[c]);
        px[3] = 255;
        if (bad) {
            px[0] = 255, px[1] = 0, px[2] = 255;
            continue;
        }
        float shown[3];
        for (uint32_t c = 0; c < 3; c++) shown[c] = c < n ? (v[c] - lo) / width : 0;
        if (n == 1) shown[1] = shown[2] = shown[0];
        for (int c = 0; c < 3; c++) px[c] = toByte(shown[c]);
    }
}

void clearOutput(const std::string& directory) {
    std::error_code ignored;
    std::filesystem::path root(directory);
    auto subfolders = [&](const std::filesystem::path& of) {
        std::vector<std::filesystem::path> out;
        for (auto& entry : std::filesystem::directory_iterator(of, ignored))
            if (entry.is_directory(ignored)) out.push_back(entry.path());
        return out;
    };
    // A capture folder, and the per-pass capture folders inside it. A folder
    // counts as a pass folder when it holds a capture.json.
    auto clearCapture = [&](const std::filesystem::path& dir) {
        clearCaptureFiles(dir);
        for (auto& sub : subfolders(dir)) {
            if (!std::filesystem::exists(sub / "capture.json", ignored)) continue;
            clearCaptureFiles(sub);
            std::filesystem::remove(sub, ignored); // only succeeds if nothing else is in it
        }
    };

    for (auto& dir : subfolders(root)) {
        std::string name = dir.filename().string();
        const std::string prefix = "trigger_frame_";
        if (!startsWith(name, prefix.c_str()) || name.size() == prefix.size() ||
            name.find_first_not_of("0123456789", prefix.size()) != std::string::npos)
            continue;
        clearCapture(dir);
        std::filesystem::remove(dir, ignored);
    }
    clearCapture(root);
    std::filesystem::remove(root / "timeline.csv", ignored);
}

void writeCapture(const std::string& directory, const Frame& frame,
                  const std::vector<WatchStats>& stats, const CaptureInfo& info) {
    std::filesystem::create_directories(directory);
    auto at = [&](const std::string& name) { return (std::filesystem::path(directory) / name).string(); };
    const size_t pixels = (size_t)frame.width * frame.height;

    ordered_json doc;
    doc["frame"] = info.frame;
    doc["time"] = info.time;
    doc["reason"] = info.reason;
    doc["size"] = {frame.width, frame.height};
    doc["device"] = info.device;
    doc["pass"] = info.pass;
    doc["shader"] = info.shader;

    // The colour target. Float targets also get their raw values saved.
    if (!frame.colorFloat.empty()) {
        std::vector<uint8_t> rgba(pixels * 4);
        colorPixels(frame, rgba.data());
        writePng(at("color.png"), frame.width, frame.height, rgba);
        writeNpy(at("color.npy"), frame.width, frame.height, 4, frame.colorFloat);
        doc["color"] = {{"image", "color.png"}, {"data", "color.npy"}};
    } else {
        writePng(at("color.png"), frame.width, frame.height, frame.color);
        doc["color"] = {{"image", "color.png"}};
    }

    // Two watches of the same expression get their line numbers added to
    // tell their files apart.
    std::vector<std::string> stems;
    for (auto& watch : frame.watches) stems.push_back(fileStem(watch.watch));
    for (size_t i = 0; i < stems.size(); i++) {
        if (std::count(stems.begin(), stems.end(), stems[i]) < 2) continue;
        std::string shared = stems[i];
        for (size_t j = i; j < stems.size(); j++)
            if (stems[j] == shared) stems[j] += "_L" + std::to_string(frame.watches[j].watch.line);
    }

    ordered_json watches = ordered_json::array();
    for (size_t w = 0; w < frame.watches.size(); w++) {
        const WatchResult& watch = frame.watches[w];
        const WatchStats& s = stats[w];
        const uint32_t n = watch.components;

        ordered_json entry;
        entry["name"] = watch.watch.name;
        entry["line"] = watch.watch.line;
        entry["trigger"] = watch.watch.trigger;
        entry["stage"] = watch.watch.stage();
        entry["type"] = typeName(watch);
        entry["coveredPixels"] = s.covered;
        if (watch.kind == WatchKind::None) {
            entry["note"] = "no pixel executed this watch";
            watches.push_back(entry);
            continue;
        }
        if (watch.watch.trigger) entry["firedPixels"] = s.fired;
        entry["min"] = numbers(s.min, s.finite, n);
        entry["max"] = numbers(s.max, s.finite, n);
        entry["mean"] = numbers(s.mean, s.finite, n);
        entry["nanComponents"] = s.nanCount;
        entry["infComponents"] = s.infCount;

        float range[2];
        previewRange(watch, s, range);
        std::vector<uint8_t> rgba(pixels * 4);
        previewPixels(watch, range, rgba.data());
        const std::string& stem = stems[w];
        writePng(at(stem + ".png"), frame.width, frame.height, rgba);
        entry["image"] = stem + ".png";
        // The mesh drawn where this watch puts it, when that was asked for.
        for (auto& shape : frame.shapes) {
            if (shape.watch != w || !startsWith(stem, kWatchPrefix)) continue;
            const std::string file = kShapePrefix + stem.substr(strlen(kWatchPrefix)) + ".png";
            if (shape.colorFloat.empty()) {
                writePng(at(file), frame.width, frame.height, shape.color);
            } else {
                Frame drawn;
                drawn.width = frame.width, drawn.height = frame.height;
                drawn.colorFloat = shape.colorFloat;
                std::vector<uint8_t> bytes(pixels * 4);
                colorPixels(drawn, bytes.data());
                writePng(at(file), frame.width, frame.height, bytes);
            }
            entry["shape"] = file;
        }
        entry["imageRange"] = {range[0], range[1]};

        std::vector<float> raw(pixels * n);
        for (size_t i = 0; i < pixels; i++)
            for (uint32_t c = 0; c < n; c++) raw[i * n + c] = watch.values[i * 4 + c];
        writeNpy(at(stem + ".npy"), frame.width, frame.height, n, raw);
        entry["data"] = stem + ".npy";
        watches.push_back(entry);
    }
    doc["watches"] = watches;

    ordered_json uniforms = ordered_json::object();
    for (auto& [path, values] : info.uniforms) {
        ordered_json a = ordered_json::array();
        for (double v : values) a.push_back(number(v));
        uniforms[path] = a;
    }
    doc["uniforms"] = uniforms;
    doc["textures"] = info.textures;

    std::ofstream out(temporary(at("capture.json")));
    if (!out) throw std::runtime_error("cannot write '" + at("capture.json") + "'");
    out << doc.dump(2) << "\n";
    out.close();
    commit(at("capture.json"));
}

} // namespace gpuspy
