#include "document.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>

using json = gpuspy::JsonText::Json;

namespace gpuspy {
namespace {

std::string spaces(size_t n) { return std::string(n, ' '); }

// A number as short as it can be written and still be the same float, which
// is what gpuspy computes with: 0.1 rather than 0.10000000149011612.
std::string number(double v) {
    if (!std::isfinite(v)) return "0";
    char text[40];
    for (int digits = 1; digits <= 17; digits++) {
        snprintf(text, sizeof text, "%.*g", digits, v);
        if ((float)std::strtod(text, nullptr) == (float)v) break;
    }
    return text;
}

std::string scalar(const json& v) {
    if (v.is_number_float()) return number(v.get<double>());
    return v.dump();
}

// How deep the lists and objects inside go: 0 for a number, 1 for [1, 2].
size_t depth(const json& v) {
    if (!v.is_structured()) return 0;
    size_t most = 0;
    for (auto& item : v) most = std::max(most, depth(item));
    return most + 1;
}

std::string oneLine(const json& v) {
    if (!v.is_structured()) return scalar(v);
    if (v.empty()) return v.is_object() ? "{}" : "[]";
    std::string out = v.is_object() ? "{ " : "[";
    bool first = true;
    for (auto it = v.begin(); it != v.end(); ++it) {
        out += first ? "" : ", ";
        first = false;
        if (v.is_object()) out += json(it.key()).dump() + ": ";
        out += oneLine(it.value());
    }
    return out + (v.is_object() ? " }" : "]");
}

} // namespace

JsonText::JsonText(std::string text) : text_(std::move(text)) {
    try {
        const json parsed = json::parse(text_, nullptr, true, /*ignore_comments=*/true);
        (void)parsed;
    } catch (const json::parse_error& e) {
        throw std::runtime_error(e.what());
    }
    parse();
}

std::string JsonText::format(const json& value, size_t indent) {
    if (!value.is_structured() || value.empty()) return oneLine(value);
    const std::string line = oneLine(value);
    if (depth(value) <= 2 && indent + line.size() <= 90) return line;
    std::string out = value.is_object() ? "{\n" : "[\n";
    size_t i = 0;
    for (auto it = value.begin(); it != value.end(); ++it, ++i) {
        out += spaces(indent + 2);
        if (value.is_object()) out += json(it.key()).dump() + ": ";
        out += format(it.value(), indent + 2);
        out += i + 1 < value.size() ? ",\n" : "\n";
    }
    return out + spaces(indent) + (value.is_object() ? "}" : "]");
}

void JsonText::fail(size_t at, const std::string& what) const {
    size_t line = 1 + (size_t)std::count(text_.begin(), text_.begin() + (long)std::min(at, text_.size()), '\n');
    throw std::runtime_error("line " + std::to_string(line) + ": " + what);
}

void JsonText::skip(size_t& at) const {
    while (at < text_.size()) {
        const char c = text_[at];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            at++;
        } else if (c == '/' && at + 1 < text_.size() && text_[at + 1] == '/') {
            at = text_.find('\n', at);
            if (at == std::string::npos) at = text_.size();
        } else if (c == '/' && at + 1 < text_.size() && text_[at + 1] == '*') {
            at = text_.find("*/", at + 2);
            at = at == std::string::npos ? text_.size() : at + 2;
        } else {
            return;
        }
    }
}

std::string JsonText::parseString(size_t& at) {
    const size_t begin = at++;
    while (at < text_.size() && text_[at] != '"') at += text_[at] == '\\' ? 2 : 1;
    if (at >= text_.size()) fail(begin, "a string that does not end");
    at++;
    return json::parse(text_.substr(begin, at - begin)).get<std::string>();
}

size_t JsonText::parseValue(size_t& at) {
    const size_t index = nodes_.size();
    nodes_.push_back({});
    nodes_[index].begin = at;
    if (at >= text_.size()) fail(at, "a value is missing");
    const char c = text_[at];
    if (c == '{' || c == '[') {
        const bool object = c == '{';
        nodes_[index].kind = object ? Node::Object : Node::Array;
        at++;
        skip(at);
        if (at < text_.size() && text_[at] == (object ? '}' : ']')) {
            at++;
        } else {
            while (true) {
                if (object) {
                    if (at >= text_.size() || text_[at] != '"') fail(at, "a key is missing");
                    const size_t keyBegin = at;
                    std::string key = parseString(at);
                    skip(at);
                    if (at >= text_.size() || text_[at] != ':') fail(at, "':' is missing");
                    at++;
                    skip(at);
                    const size_t child = parseValue(at);
                    nodes_[index].members.push_back({std::move(key), keyBegin, child});
                } else {
                    const size_t child = parseValue(at);
                    nodes_[index].items.push_back(child);
                }
                skip(at);
                if (at < text_.size() && text_[at] == ',') {
                    at++;
                    skip(at);
                    continue;
                }
                if (at < text_.size() && text_[at] == (object ? '}' : ']')) {
                    at++;
                    break;
                }
                fail(at, "',' is missing");
            }
        }
    } else if (c == '"') {
        parseString(at);
    } else {
        while (at < text_.size() && !std::strchr(",}] \t\r\n/", text_[at])) at++;
        if (at == nodes_[index].begin) fail(at, "a value is missing");
    }
    nodes_[index].end = at;
    return index;
}

void JsonText::parse() {
    nodes_.clear();
    size_t at = 0;
    skip(at);
    parseValue(at);
    skip(at);
    if (at != text_.size()) fail(at, "more text after the end");
}

const JsonText::Node* JsonText::find(const Path& path) const {
    const Node* node = &nodes_[0];
    for (auto& key : path) {
        if (const std::string* name = std::get_if<std::string>(&key)) {
            if (node->kind != Node::Object) return nullptr;
            const Node* found = nullptr;
            for (auto& member : node->members)
                if (member.key == *name) found = &nodes_[member.node];
            if (!found) return nullptr;
            node = found;
        } else {
            const size_t index = std::get<size_t>(key);
            if (node->kind != Node::Array || index >= node->items.size()) return nullptr;
            node = &nodes_[node->items[index]];
        }
    }
    return node;
}

const JsonText::Node& JsonText::at(const Path& path) const {
    const Node* node = find(path);
    if (!node) {
        std::string where;
        for (auto& key : path)
            where += std::holds_alternative<std::string>(key) ? "." + std::get<std::string>(key)
                                                               : "[" + std::to_string(std::get<size_t>(key)) + "]";
        throw std::runtime_error("the project file has nothing at " + (where.empty() ? "the top" : where));
    }
    return *node;
}

bool JsonText::has(const Path& path) const { return find(path) != nullptr; }

std::string JsonText::raw(const Path& path) const {
    const Node& node = at(path);
    return text_.substr(node.begin, node.end - node.begin);
}

json JsonText::value(const Path& path) const { return json::parse(raw(path), nullptr, true, true); }

size_t JsonText::size(const Path& path) const {
    const Node& node = at(path);
    return node.kind == Node::Object ? node.members.size() : node.items.size();
}

std::vector<std::string> JsonText::keys(const Path& path) const {
    std::vector<std::string> out;
    for (auto& member : at(path).members) out.push_back(member.key);
    return out;
}

size_t JsonText::indentAt(const Path& path) const { return indentOf(at(path).begin); }

size_t JsonText::lineStart(size_t at) const {
    while (at > 0 && text_[at - 1] != '\n') at--;
    return at;
}

size_t JsonText::indentOf(size_t at) const {
    size_t i = lineStart(at), n = 0;
    while (i < text_.size() && (text_[i] == ' ' || text_[i] == '\t')) i++, n++;
    return n;
}

bool JsonText::startsLine(size_t at) const {
    for (size_t i = lineStart(at); i < at; i++)
        if (text_[i] != ' ' && text_[i] != '\t') return false;
    return true;
}

std::string JsonText::reindent(const std::string& raw, size_t from, size_t to) {
    std::string out;
    size_t at = 0;
    bool first = true;
    while (at <= raw.size()) {
        size_t end = raw.find('\n', at);
        if (end == std::string::npos) end = raw.size();
        std::string line = raw.substr(at, end - at);
        if (!first) {
            size_t lead = 0;
            while (lead < line.size() && line[lead] == ' ') lead++;
            const size_t want = lead >= from ? lead - from + to : to;
            line = lead == line.size() ? std::string() : spaces(want) + line.substr(lead);
            out += "\n";
        }
        out += line;
        first = false;
        at = end + 1;
    }
    return out;
}

void JsonText::replace(size_t begin, size_t end, const std::string& with) {
    std::string before = std::move(text_);
    text_ = before.substr(0, begin) + with + before.substr(end);
    try {
        parse();
    } catch (...) {
        text_ = std::move(before);
        parse();
        throw;
    }
}

void JsonText::insertElement(const Path& path, size_t index, const std::string& key, const json* value,
                             const std::string* raw, size_t rawIndent, const std::string& comment) {
    const Node container = at(path);
    const bool keyed = container.kind == Node::Object;
    if (container.kind == Node::Scalar) throw std::runtime_error("cannot add to a value that is no object or list");
    const size_t n = keyed ? container.members.size() : container.items.size();
    index = std::min(index, n);
    auto startOf = [&](size_t i) { return keyed ? container.members[i].keyBegin : nodes_[container.items[i]].begin; };
    auto endOf = [&](size_t i) { return nodes_[keyed ? container.members[i].node : container.items[i]].end; };
    auto element = [&](size_t indent) {
        const std::string text = value ? format(*value, indent) : reindent(*raw, rawIndent, indent);
        return (keyed ? json(key).dump() + ": " : "") + text;
    };
    // The comment lines that go above it, each indented like it; they end
    // in a line break and the indentation of the element's own line.
    auto above = [&](size_t indent) {
        std::string out;
        size_t at = 0;
        while (at < comment.size()) {
            size_t end = comment.find('\n', at);
            if (end == std::string::npos) end = comment.size();
            out += comment.substr(at, end - at) + "\n" + spaces(indent);
            at = end + 1;
        }
        return out;
    };

    if (n == 0) {
        const size_t indent = indentOf(container.begin);
        const std::string one = element(indent + 2);
        const bool lines = one.find('\n') != std::string::npos || (!keyed && !one.empty() && one[0] == '{') ||
                           container.begin == nodes_[0].begin;
        const std::string open = keyed ? "{" : "[", close = keyed ? "}" : "]";
        replace(container.begin, container.end,
                lines ? open + "\n" + spaces(indent + 2) + above(indent + 2) + one + "\n" + spaces(indent) + close
                      : keyed ? "{ " + one + " }" : "[" + one + "]");
        return;
    }
    const bool lines = text_.substr(container.begin, startOf(0) - container.begin).find('\n') != std::string::npos;
    if (!lines) {
        // On one line while it stays short; else a member per line.
        const size_t indent = indentOf(container.begin);
        const std::string one = element(indent);
        const size_t length = container.end - lineStart(container.end) + one.size() + 2;
        if (comment.empty() && one.find('\n') == std::string::npos && length <= 90) {
            if (index < n) replace(startOf(index), startOf(index), one + ", ");
            else replace(endOf(n - 1), endOf(n - 1), ", " + one);
            return;
        }
        std::vector<std::string> all;
        for (size_t i = 0; i < n; i++) {
            const std::string text = text_.substr(startOf(i), endOf(i) - startOf(i));
            all.push_back(reindent(text, indent, indent + 2));
        }
        all.insert(all.begin() + (long)index, above(indent + 2) + element(indent + 2));
        std::string out = keyed ? "{\n" : "[\n";
        for (size_t i = 0; i < all.size(); i++)
            out += spaces(indent + 2) + all[i] + (i + 1 < all.size() ? ",\n" : "\n");
        replace(container.begin, container.end, out + spaces(indent) + (keyed ? "}" : "]"));
        return;
    }
    const size_t indent = indentOf(startOf(0));
    if (index < n) {
        const std::string one = element(indent);
        const size_t at = startOf(index);
        replace(at, at, above(indent) + one + ",\n" + spaces(indent));
        return;
    }
    const size_t last = endOf(n - 1);
    // After the last one, and after a comment on its line.
    size_t p = last;
    while (p < text_.size() && (text_[p] == ' ' || text_[p] == '\t')) p++;
    if (text_.compare(p, 2, "//") == 0) p = text_.find('\n', p);
    if (p != std::string::npos && p > 0 && text_[p - 1] == '\r') p--;
    if (p != std::string::npos && p < text_.size() && (text_[p] == '\n' || text_[p] == '\r')) {
        // One change, so that the text is JSON at every step.
        replace(last, p, "," + text_.substr(last, p - last) + "\n" + spaces(indent) + above(indent) + element(indent));
    } else {
        replace(last, last, ",\n" + spaces(indent) + above(indent) + element(indent));
    }
}

void JsonText::set(const Path& path, const json& value) {
    if (const Node* node = find(path)) {
        replace(node->begin, node->end, format(value, indentOf(node->begin)));
        return;
    }
    if (path.empty() || !std::holds_alternative<std::string>(path.back()))
        throw std::runtime_error("cannot add to a list with set()");
    const Path parent(path.begin(), path.end() - 1);
    const std::string& key = std::get<std::string>(path.back());
    if (has(parent)) insertElement(parent, SIZE_MAX, key, &value, nullptr, 0);
    else set(parent, json::object({{key, value}}));
}

void JsonText::setRaw(const Path& path, const std::string& raw, size_t rawIndent, const std::string& comment) {
    if (const Node* node = find(path)) {
        replace(node->begin, node->end, reindent(raw, rawIndent, indentOf(node->begin)));
        return;
    }
    if (path.empty() || !std::holds_alternative<std::string>(path.back()))
        throw std::runtime_error("cannot add to a list with setRaw()");
    const Path parent(path.begin(), path.end() - 1);
    if (!has(parent)) set(parent, json::object());
    insertElement(parent, SIZE_MAX, std::get<std::string>(path.back()), nullptr, &raw, rawIndent, comment);
}

void JsonText::insert(const Path& list, size_t index, const json& value) {
    if (at(list).kind != Node::Array) throw std::runtime_error("cannot insert into a value that is no list");
    insertElement(list, index, "", &value, nullptr, 0);
}

void JsonText::insertRaw(const Path& list, size_t index, const std::string& raw, size_t rawIndent) {
    if (at(list).kind != Node::Array) throw std::runtime_error("cannot insert into a value that is no list");
    insertElement(list, index, "", nullptr, &raw, rawIndent);
}

size_t JsonText::commentStart(size_t start) const {
    size_t line = lineStart(start);
    if (!startsLine(start)) return line;
    while (line > 0) {
        const size_t above = lineStart(line - 1);
        size_t first = above;
        while (first < line && (text_[first] == ' ' || text_[first] == '\t')) first++;
        if (text_.compare(first, 2, "//") != 0) break;
        line = above;
    }
    return line;
}

size_t JsonText::elementStart(const Path& path) const {
    if (path.empty()) throw std::runtime_error("the whole document is no member");
    const Path parentPath(path.begin(), path.end() - 1);
    const Node& container = at(parentPath);
    if (const std::string* key = std::get_if<std::string>(&path.back())) {
        for (auto& member : container.members)
            if (member.key == *key) return member.keyBegin;
    } else if (std::get<size_t>(path.back()) < container.items.size()) {
        return nodes_[container.items[std::get<size_t>(path.back())]].begin;
    }
    return at(path).begin; // throws
}

std::string JsonText::commentAbove(const Path& path) const {
    const size_t start = elementStart(path);
    const size_t from = commentStart(start), to = lineStart(start);
    std::string out;
    for (size_t at = from; at < to;) {
        const size_t end = text_.find('\n', at);
        size_t first = at;
        while (text_[first] == ' ' || text_[first] == '\t') first++;
        size_t last = end;
        if (last > first && text_[last - 1] == '\r') last--;
        out += (out.empty() ? "" : "\n") + text_.substr(first, last - first);
        at = end + 1;
    }
    return out;
}

void JsonText::remove(const Path& path, bool withComment) {
    if (withComment && !path.empty()) {
        const size_t start = elementStart(path);
        const size_t from = commentStart(start), to = lineStart(start);
        if (from < to) replace(from, to, "");
    }
    if (path.empty()) throw std::runtime_error("cannot remove the whole document");
    const Path parentPath(path.begin(), path.end() - 1);
    const Node container = at(parentPath);
    const bool keyed = container.kind == Node::Object;
    size_t index = SIZE_MAX;
    const size_t n = keyed ? container.members.size() : container.items.size();
    if (keyed) {
        for (size_t i = 0; i < n; i++)
            if (container.members[i].key == std::get<std::string>(path.back())) index = i;
    } else if (std::holds_alternative<size_t>(path.back())) {
        index = std::get<size_t>(path.back());
    }
    if (index >= n) return;
    auto startOf = [&](size_t i) { return keyed ? container.members[i].keyBegin : nodes_[container.items[i]].begin; };
    auto endOf = [&](size_t i) { return nodes_[keyed ? container.members[i].node : container.items[i]].end; };

    if (n == 1) {
        replace(container.begin, container.end, keyed ? "{}" : "[]");
        return;
    }
    const size_t s = startOf(index), e = endOf(index);
    if (index + 1 < n) {
        // Up to and with the comma after it, and the rest of its line.
        size_t p = e;
        skip(p);
        if (p >= text_.size() || text_[p] != ',') fail(p, "',' is missing");
        p++;
        size_t q = p;
        while (q < text_.size() && (text_[q] == ' ' || text_[q] == '\t')) q++;
        if (text_.compare(q, 2, "//") == 0) q = std::min(text_.find('\n', q), text_.size());
        if (q < text_.size() && text_[q] == '\r') q++;
        if (q < text_.size() && text_[q] == '\n' && startsLine(s)) replace(lineStart(s), q + 1, "");
        else replace(s, q, "");
        return;
    }
    // The last one: its lines, and the comma after the one before it.
    size_t comma = endOf(index - 1);
    skip(comma);
    if (comma >= text_.size() || text_[comma] != ',') fail(comma, "',' is missing");
    size_t from = s, to = e;
    size_t q = e;
    while (q < text_.size() && (text_[q] == ' ' || text_[q] == '\t')) q++;
    if (text_.compare(q, 2, "//") == 0) to = std::min(text_.find('\n', q), text_.size());
    // From the end of the line of the comma, which keeps a comment there,
    // so that no empty lines are left before the closing bracket.
    from = comma + 1;
    if (startsLine(s)) {
        while (from < s && (text_[from] == ' ' || text_[from] == '\t')) from++;
        if (text_.compare(from, 2, "//") == 0) from = text_.find('\n', from);
        if (from > comma + 1 && text_[from - 1] == '\r') from--;
    }
    replace(comma, to, text_.substr(comma + 1, from - comma - 1));
}

void JsonText::swap(const Path& list, size_t a, size_t b) {
    if (a == b) return;
    const Node container = at(list);
    if (container.kind != Node::Array || a >= container.items.size() || b >= container.items.size())
        throw std::runtime_error("no such items to swap");
    if (a > b) std::swap(a, b);
    const Node first = nodes_[container.items[a]], second = nodes_[container.items[b]];
    const std::string firstText = text_.substr(first.begin, first.end - first.begin);
    const std::string secondText = text_.substr(second.begin, second.end - second.begin);
    std::string out = text_.substr(0, first.begin) + secondText +
                      text_.substr(first.end, second.begin - first.end) + firstText + text_.substr(second.end);
    replace(0, text_.size(), out);
}

} // namespace gpuspy
