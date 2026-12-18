#include "platform.h"

#include <cstdint>
#include <cstdlib>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>

#include <vector>
#endif

namespace gpuspy {

const char* version() {
    return GPUSPY_VERSION;
}

std::filesystem::path programDirectory() {
    std::error_code failed;
#if defined(_WIN32)
    wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(nullptr, path, (DWORD)(sizeof path / sizeof path[0]));
    if (length == 0 || length >= sizeof path / sizeof path[0]) return {};
    return std::filesystem::path(path).parent_path();
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size + 1, 0);
    if (_NSGetExecutablePath(path.data(), &size) != 0) return {};
    const std::filesystem::path real = std::filesystem::canonical(path.data(), failed);
    return failed ? std::filesystem::path() : real.parent_path();
#else
    const std::filesystem::path real = std::filesystem::read_symlink("/proc/self/exe", failed);
    return failed ? std::filesystem::path() : real.parent_path();
#endif
}

std::string shaderDirectory() {
    std::error_code failed;
    const std::filesystem::path program = programDirectory();
    if (!program.empty() && std::filesystem::exists(program / "shaders" / "gpuspy.slang", failed))
        return (program / "shaders").string();
    return GPUSPY_SHADER_DIR;
}

std::filesystem::path configDirectory() {
    auto set = [](const char* name) -> std::string {
        const char* value = std::getenv(name);
        return value ? value : "";
    };
#if defined(_WIN32)
    const std::string appData = set("APPDATA");
    if (!appData.empty()) return std::filesystem::path(appData) / "gpuspy";
    return {};
#else
    const std::string config = set("XDG_CONFIG_HOME"), home = set("HOME");
    if (!config.empty()) return std::filesystem::path(config) / "gpuspy";
    if (!home.empty()) return std::filesystem::path(home) / ".config" / "gpuspy";
    return {};
#endif
}

} // namespace gpuspy
