// The preview window: shows every pass and every watch of a project while it
// plays, reads the values under the mouse, and reloads when a file changes.
#pragma once
#include "session.h"

#include <string>

namespace gpuspy {

struct ViewOptions {
    std::string project;
    std::string out = "gpuspy-out"; // where "Save capture" writes
    float scale = 0;                // size of the interface; 0 takes it from the monitor
};

// Opens the window and returns when it is closed. `host.gpuOptions` may carry
// the device filter and the validation switch; the device must not exist yet.
int view(Host& host, const ViewOptions& options);

} // namespace gpuspy
