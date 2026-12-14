// Notices when files change on disk, for hot reload. It compares modification
// time and size on every poll, which also works with editors that save by
// writing a new file and renaming it over the old one.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gpuspy {

class FileWatcher {
public:
    // Replaces the set of files. A file that was already being watched keeps
    // its remembered state, so a change made since the last poll is not lost.
    void setFiles(const std::vector<std::string>& files);

    // Files that changed, appeared or disappeared since the last poll.
    std::vector<std::string> poll();

    size_t size() const { return files_.size(); }

private:
    struct State {
        bool exists = false;
        int64_t modified = 0;
        uint64_t size = 0;
        bool operator==(const State&) const = default;
    };
    static State stateOf(const std::string& path);
    std::map<std::string, State> files_;
};

} // namespace gpuspy
