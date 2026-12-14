// Aggregates watched values and writes a captured frame to disk.
#pragma once
#include "renderer.h"

#include <map>
#include <string>
#include <vector>

namespace gpuspy {

// Statistics over the pixels where a watch was executed.
struct WatchStats {
    uint32_t covered = 0;   // pixels that executed the watch
    uint32_t nanCount = 0;  // components that are NaN
    uint32_t infCount = 0;  // components that are +-infinity
    uint32_t fired = 0;     // triggers only: pixels where the condition was true
    // Per component, over finite values only. `finite[c]` is false when the
    // component had no finite value at all; min, max and mean are then unset.
    bool finite[4] = {false, false, false, false};
    float min[4] = {0, 0, 0, 0};
    float max[4] = {0, 0, 0, 0};
    double mean[4] = {0, 0, 0, 0};
};

WatchStats computeStats(const WatchResult& watch);

const char* kindName(WatchKind kind);
std::string typeName(const WatchResult& watch); // "float3", "bool", ...

// The colour target as 8-bit RGBA, the way color.png shows it: float targets
// are converted from linear to sRGB. `rgba` holds width * height * 4 bytes.
void colorPixels(const Frame& frame, uint8_t* rgba);

// Picture of a watch as 8-bit RGBA. Values are mapped from range[0]..range[1]
// to black..white (or to red, green and blue for vectors). Pixels that did not
// run the watch are transparent; NaN and infinite pixels are magenta.
void previewPixels(const WatchResult& watch, const float range[2], uint8_t* rgba);

// The range previewPixels is given by default: 0..1 when every value is
// inside it, otherwise the watch's own minimum to maximum.
void previewRange(const WatchResult& watch, const WatchStats& stats, float range[2]);

struct CaptureInfo {
    uint32_t frame = 0;
    float time = 0;
    std::string device;
    std::string pass;   // name of the pass this frame belongs to
    std::string shader;
    std::string reason; // why this frame was captured
    std::map<std::string, std::vector<double>> uniforms; // resolved values for this frame
    std::map<std::string, std::string> textures;
};

// Writes color.png, one PNG preview and one .npy (raw float32, height x width x
// components) per watch, and capture.json describing all of it. Files are
// named after the watch ("watch_albedo.png", "trigger_isnan_x_.png") and are
// replaced atomically.
void writeCapture(const std::string& directory, const Frame& frame,
                  const std::vector<WatchStats>& stats, const CaptureInfo& info);

// Removes what earlier runs wrote into an output directory (capture files,
// timeline.csv, trigger_frame_NNNN folders), so that watches that no longer
// exist do not leave files behind. Other files are left alone.
void clearOutput(const std::string& directory);

} // namespace gpuspy
