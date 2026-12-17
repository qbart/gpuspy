// Formulas for inputs that change from frame to frame, as written in a project
// file after an '=': "sin(time * 2) * 0.5 + 0.5".
#pragma once
#include <string>
#include <vector>

namespace gpuspy {

// What a formula can refer to by name, besides `pi`.
struct FormulaVariables {
    double time = 0;      // seconds since frame 0
    double deltaTime = 0; // seconds per frame
    double frame = 0;     // frame number, from 0
    double width = 0;     // size of the pass's target in pixels
    double height = 0;
};

// One formula giving one number. The operators are + - * / % and brackets;
// the functions are those of a shader (sin, clamp, mix, smoothstep, ...), see
// formulaHelp().
class Formula {
public:
    Formula() = default; // empty: no formula
    // Throws std::runtime_error that says what is wrong and where in the text.
    explicit Formula(const std::string& text);

    bool empty() const { return steps_.empty(); }
    const std::string& text() const { return text_; }
    double evaluate(const FormulaVariables& variables) const;

private:
    friend struct FormulaParser;
    struct Step {
        int op = 0;        // a number, a variable, an operator or a function
        int index = 0;     // which variable or function
        double number = 0;
    };
    std::string text_;
    std::vector<Step> steps_; // in the order they are carried out, on a stack
};

// The variables and functions a formula can use, in a sentence for messages.
std::string formulaHelp();

} // namespace gpuspy
