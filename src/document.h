// A JSON file with comments, changed in place: what a change does not touch
// keeps its comments, its order and its layout. The window's editor writes
// project files through this, so that a file someone wrote by hand stays
// theirs.
#pragma once
#include <json.hpp>

#include <cstddef>
#include <string>
#include <variant>
#include <vector>

namespace gpuspy {

class JsonText {
public:
    // A place in the document: keys of objects and positions in lists, from
    // the top down. {} is the whole document.
    using Key = std::variant<std::string, size_t>;
    using Path = std::vector<Key>;
    // Values keep the order their members were given in.
    using Json = nlohmann::ordered_json;

    // Throws std::runtime_error saying where the text is not JSON.
    explicit JsonText(std::string text);

    const std::string& text() const { return text_; }

    bool has(const Path& path) const;
    // The value there, without its comments. Throws if there is none.
    Json value(const Path& path) const;
    // The text of the value there, comments inside it included.
    std::string raw(const Path& path) const;
    // How many members an object, or items a list, has.
    size_t size(const Path& path) const;
    // The keys of an object, in the order of the file.
    std::vector<std::string> keys(const Path& path) const;
    // The indentation of the line the value there starts on.
    size_t indentAt(const Path& path) const;

    // Puts `value` there: replaces what is there, or adds it as the last
    // member of its object, making the objects on the way that are missing.
    void set(const Path& path, const Json& value);
    // The same with the value as JSON text, which may hold comments: the
    // text of a value from elsewhere, whose lines after the first were
    // indented `rawIndent` spaces there (see indentAt).
    void setRaw(const Path& path, const std::string& raw, size_t rawIndent, const std::string& comment = {});
    // Takes the member or the list item away, with its comma, and with
    // the comment lines right above it when `withComment`.
    void remove(const Path& path, bool withComment = false);
    // The comment lines right above a member or item, without their
    // indentation: what it says about it. Empty if there are none.
    std::string commentAbove(const Path& path) const;
    // Puts a new item into a list at `index` (its size: at the end).
    void insert(const Path& list, size_t index, const Json& value);
    void insertRaw(const Path& list, size_t index, const std::string& raw, size_t rawIndent);
    // Swaps two items of a list.
    void swap(const Path& list, size_t a, size_t b);

    // How a new value is written: short lists and objects on one line,
    // longer ones a member per line, indented two spaces from `indent`.
    static std::string format(const Json& value, size_t indent = 0);

private:
    struct Node {
        enum Kind { Object, Array, Scalar } kind = Scalar;
        size_t begin = 0, end = 0; // the value's text
        struct Member {
            std::string key;
            size_t keyBegin = 0;
            size_t node = 0;
        };
        std::vector<Member> members; // objects
        std::vector<size_t> items;   // lists
    };

    void parse();
    size_t parseValue(size_t& at);
    void skip(size_t& at) const;
    [[noreturn]] void fail(size_t at, const std::string& what) const;
    std::string parseString(size_t& at);
    const Node* find(const Path& path) const;
    const Node& at(const Path& path) const;
    void replace(size_t begin, size_t end, const std::string& with);
    // Adds a member (`key` not empty) or an item: either `value`, or `raw`
    // indented `rawIndent` where it came from.
    void insertElement(const Path& container, size_t index, const std::string& key, const Json* value,
                       const std::string* raw, size_t rawIndent, const std::string& comment = {});
    // Where the comment lines right above the element at `start` begin;
    // `start`'s line start when there are none.
    size_t commentStart(size_t start) const;
    size_t elementStart(const Path& path) const;
    size_t lineStart(size_t at) const;
    size_t indentOf(size_t at) const; // spaces before the first thing on that line
    bool startsLine(size_t at) const; // only spaces before it on its line
    static std::string reindent(const std::string& raw, size_t from, size_t to);

    std::string text_;
    std::vector<Node> nodes_; // nodes_[0] is the document
};

} // namespace gpuspy
