#pragma once

#include <filesystem>
#include <string>

namespace gpuspy {

// What `gpuspy --version` prints: the tag a release was built from, or "dev".
const char* version();

// The folder the running program is in; empty if it cannot be told.
std::filesystem::path programDirectory();

// The folder gpuspy.slang is in: "shaders" next to the program, as a release
// has it, else that of the source tree the program was built from.
std::string shaderDirectory();

// Where gpuspy keeps what it remembers between runs: $XDG_CONFIG_HOME/gpuspy
// or ~/.config/gpuspy, on Windows %APPDATA%\gpuspy. Empty if there is nowhere.
std::filesystem::path configDirectory();

} // namespace gpuspy
