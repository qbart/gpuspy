#include "filewatch.h"

#include <filesystem>

namespace gpuspy {

FileWatcher::State FileWatcher::stateOf(const std::string& path) {
    State s;
    std::error_code error;
    auto time = std::filesystem::last_write_time(path, error);
    if (error) return s;
    auto size = std::filesystem::file_size(path, error);
    if (error) return s;
    s.exists = true;
    s.modified = (int64_t)time.time_since_epoch().count();
    s.size = (uint64_t)size;
    return s;
}

void FileWatcher::setFiles(const std::vector<std::string>& files) {
    std::map<std::string, State> next;
    for (auto& file : files) {
        auto known = files_.find(file);
        next[file] = known != files_.end() ? known->second : stateOf(file);
    }
    files_ = std::move(next);
}

std::vector<std::string> FileWatcher::poll() {
    std::vector<std::string> changed;
    for (auto& [path, state] : files_) {
        State now = stateOf(path);
        if (now == state) continue;
        state = now;
        changed.push_back(path);
    }
    return changed;
}

} // namespace gpuspy
