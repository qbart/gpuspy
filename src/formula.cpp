#include "formula.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace gpuspy {
namespace {

enum Op { kNumber, kVariable, kAdd, kSubtract, kMultiply, kDivide, kRemainder, kNegate, kCall };

const char* const kVariables[] = {"time", "deltaTime", "frame", "width", "height", "pi"};

double variable(int index, const FormulaVariables& v) {
    switch (index) {
    case 0: return v.time;
    case 1: return v.deltaTime;
    case 2: return v.frame;
    case 3: return v.width;
    case 4: return v.height;
    default: return 3.14159265358979323846;
    }
}

struct Function {
    const char* name;
    int arguments;
    double (*call)(const double* a);
};

double clampTo(double x, double low, double high) { return std::fmin(std::fmax(x, low), high); }

// Named and defined as in Slang and GLSL, both spellings where they differ.
const Function kFunctions[] = {
    {"sin", 1, [](const double* a) { return std::sin(a[0]); }},
    {"cos", 1, [](const double* a) { return std::cos(a[0]); }},
    {"tan", 1, [](const double* a) { return std::tan(a[0]); }},
    {"asin", 1, [](const double* a) { return std::asin(a[0]); }},
    {"acos", 1, [](const double* a) { return std::acos(a[0]); }},
    {"atan", 1, [](const double* a) { return std::atan(a[0]); }},
    {"atan2", 2, [](const double* a) { return std::atan2(a[0], a[1]); }},
    {"sqrt", 1, [](const double* a) { return std::sqrt(a[0]); }},
    {"pow", 2, [](const double* a) { return std::pow(a[0], a[1]); }},
    {"exp", 1, [](const double* a) { return std::exp(a[0]); }},
    {"log", 1, [](const double* a) { return std::log(a[0]); }},
    {"abs", 1, [](const double* a) { return std::fabs(a[0]); }},
    {"sign", 1, [](const double* a) { return (double)((a[0] > 0) - (a[0] < 0)); }},
    {"floor", 1, [](const double* a) { return std::floor(a[0]); }},
    {"ceil", 1, [](const double* a) { return std::ceil(a[0]); }},
    {"round", 1, [](const double* a) { return std::round(a[0]); }},
    {"frac", 1, [](const double* a) { return a[0] - std::floor(a[0]); }},
    {"fract", 1, [](const double* a) { return a[0] - std::floor(a[0]); }},
    {"fmod", 2, [](const double* a) { return std::fmod(a[0], a[1]); }},
    {"mod", 2, [](const double* a) { return a[0] - a[1] * std::floor(a[0] / a[1]); }},
    {"min", 2, [](const double* a) { return std::fmin(a[0], a[1]); }},
    {"max", 2, [](const double* a) { return std::fmax(a[0], a[1]); }},
    {"clamp", 3, [](const double* a) { return clampTo(a[0], a[1], a[2]); }},
    {"saturate", 1, [](const double* a) { return clampTo(a[0], 0, 1); }},
    {"lerp", 3, [](const double* a) { return a[0] + (a[1] - a[0]) * a[2]; }},
    {"mix", 3, [](const double* a) { return a[0] + (a[1] - a[0]) * a[2]; }},
    {"step", 2, [](const double* a) { return a[1] >= a[0] ? 1.0 : 0.0; }},
    {"smoothstep", 3, [](const double* a) {
         double t = clampTo((a[2] - a[0]) / (a[1] - a[0]), 0, 1);
         return t * t * (3 - 2 * t);
     }},
};
const int kMaxArguments = 3;

} // namespace

// Reads a formula from left to right and writes its steps in the order a
// stack machine carries them out.
struct FormulaParser {
    const std::string& text;
    std::vector<Formula::Step>& out;
    size_t at = 0;

    [[noreturn]] void fail(const std::string& problem, size_t where, bool help = false) const {
        throw std::runtime_error(problem + " at column " + std::to_string(where + 1) + " of \"" + text + "\"" +
                                 (help ? "; " + formulaHelp() : ""));
    }

    void skipSpace() {
        while (at < text.size() && std::isspace((unsigned char)text[at])) at++;
    }

    bool take(char c) {
        skipSpace();
        if (at >= text.size() || text[at] != c) return false;
        at++;
        return true;
    }

    void sum() {
        product();
        for (;;) {
            if (take('+')) product(), out.push_back({kAdd, 0, 0});
            else if (take('-')) product(), out.push_back({kSubtract, 0, 0});
            else return;
        }
    }

    void product() {
        signedValue();
        for (;;) {
            if (take('*')) signedValue(), out.push_back({kMultiply, 0, 0});
            else if (take('/')) signedValue(), out.push_back({kDivide, 0, 0});
            else if (take('%')) signedValue(), out.push_back({kRemainder, 0, 0});
            else return;
        }
    }

    void signedValue() {
        if (take('-')) {
            signedValue();
            out.push_back({kNegate, 0, 0});
        } else {
            take('+');
            value();
        }
    }

    void value() {
        skipSpace();
        const size_t start = at;
        if (at >= text.size()) fail("a value is missing", at);
        const char c = text[at];
        if (c == '(') {
            at++;
            sum();
            if (!take(')')) fail("')' is missing", at);
        } else if (std::isdigit((unsigned char)c) || c == '.') {
            const char* begin = text.c_str() + at;
            char* end = nullptr;
            const double number = std::strtod(begin, &end);
            if (end == begin) fail("not a number", at);
            at += (size_t)(end - begin);
            out.push_back({kNumber, 0, number});
        } else if (std::isalpha((unsigned char)c) || c == '_') {
            while (at < text.size() && (std::isalnum((unsigned char)text[at]) || text[at] == '_')) at++;
            const std::string name = text.substr(start, at - start);
            if (take('(')) call(name, start);
            else variableNamed(name, start);
        } else {
            fail(std::string("'") + c + "' is not expected", at);
        }
    }

    void variableNamed(const std::string& name, size_t start) {
        for (size_t i = 0; i < std::size(kVariables); i++)
            if (name == kVariables[i]) {
                out.push_back({kVariable, (int)i, 0});
                return;
            }
        for (auto& f : kFunctions)
            if (name == f.name) fail("'" + name + "' is a function and needs brackets", start);
        fail("'" + name + "' is not known", start, true);
    }

    void call(const std::string& name, size_t start) {
        int index = -1;
        for (size_t i = 0; i < std::size(kFunctions); i++)
            if (name == kFunctions[i].name) index = (int)i;
        if (index < 0) fail("'" + name + "' is not a function", start, true);
        int given = 0;
        if (!take(')')) {
            do {
                sum();
                given++;
            } while (take(','));
            if (!take(')')) fail("')' is missing", at);
        }
        const int wanted = kFunctions[index].arguments;
        if (given != wanted)
            fail("'" + name + "' takes " + std::to_string(wanted) + (wanted == 1 ? " value" : " values") +
                     ", not " + std::to_string(given), start);
        out.push_back({kCall, index, 0});
    }
};

Formula::Formula(const std::string& text) : text_(text) {
    FormulaParser parser{text_, steps_};
    parser.skipSpace();
    if (parser.at >= text_.size()) throw std::runtime_error("the formula after '=' is empty");
    parser.sum();
    parser.skipSpace();
    if (parser.at < text_.size())
        parser.fail(std::string("'") + text_[parser.at] + "' is not expected", parser.at);
}

double Formula::evaluate(const FormulaVariables& variables) const {
    // Every step leaves at most one more value than it found.
    std::vector<double> stack;
    stack.reserve(steps_.size());
    for (const Step& step : steps_) {
        if (step.op == kNumber) {
            stack.push_back(step.number);
        } else if (step.op == kVariable) {
            stack.push_back(variable(step.index, variables));
        } else if (step.op == kNegate) {
            stack.back() = -stack.back();
        } else if (step.op == kCall) {
            const Function& f = kFunctions[step.index];
            double arguments[kMaxArguments];
            for (int i = f.arguments; i-- > 0;) arguments[i] = stack.back(), stack.pop_back();
            stack.push_back(f.call(arguments));
        } else {
            const double right = stack.back();
            stack.pop_back();
            double& left = stack.back();
            if (step.op == kAdd) left += right;
            else if (step.op == kSubtract) left -= right;
            else if (step.op == kMultiply) left *= right;
            else if (step.op == kDivide) left /= right;
            else left = std::fmod(left, right);
        }
    }
    return stack.empty() ? 0 : stack.back();
}

std::string formulaHelp() {
    std::string out = "a formula can use";
    for (size_t i = 0; i < std::size(kVariables); i++) out += std::string(i ? ", " : " ") + kVariables[i];
    out += " and the functions";
    for (size_t i = 0; i < std::size(kFunctions); i++) out += std::string(i ? ", " : " ") + kFunctions[i].name;
    return out;
}

} // namespace gpuspy
