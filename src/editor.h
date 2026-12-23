// What the window's editor does to a project: the values each shader input
// can be given, a first guess for each, the files of the project's folder,
// and the changes it makes to the project file. Every change reads the file,
// changes only what it has to (see JsonText) and writes it back; whoever
// shows the project reloads it as after any other change to the file.
#pragma once
#include "document.h"
#include "shader.h"

#include <functional>
#include <string>
#include <vector>

namespace gpuspy {

using Json = JsonText::Json;

// One input of a shader, as the editor lists it.
struct InputSlot {
    enum Kind { Numbers, Texture, Sampler, Rays, Buffer, Output };
    Kind kind = Numbers;
    std::string path; // "camera.viewProj", "albedoMap"
    std::string type; // "float4x4", "Sampler2D"
    UniformField field; // for Numbers
};
// Every input of the shader, in the order inspect lists them.
std::vector<InputSlot> inputSlots(const ShaderProgram& program);

// What the editor knows of a pass of the project.
struct PassSummary {
    std::string name;
    bool grid = false;       // runs a compute shader or traces rays: a picture and no depth or mesh
};

// The files of a project's folder and the folders in it, as paths relative
// to it written with '/'. What gpuspy itself writes (gpuspy-out) is left out.
struct ProjectFiles {
    std::vector<std::string> shaders, meshes, images;
};
ProjectFiles listProjectFiles(const std::string& directory);

// One value an input can be given.
struct InputChoice {
    std::string label;   // "@viewProj", "scene.color", "numbers"
    Json value;          // what the project file gets; null: leave the input out
    std::string note;    // what it is, in a few words
    std::string group;   // choices are shown under these headings, in order
    // Values of this kind count as this choice too: "numbers" (any number or
    // list of them), "formula" ("=..."), "colour" ("#..."), "gradient".
    std::string kind;
};
// The values that fit `slot`, for the pass `index` of `passes`.
std::vector<InputChoice> choicesFor(const InputSlot& slot, const std::vector<PassSummary>& passes, size_t index,
                                    const ProjectFiles& files);
// Which of `choices` the value `current` is (null for an input the project
// leaves out); -1 if none: something written by hand.
int choiceOf(const std::vector<InputChoice>& choices, const Json& current);
// A first value for an input from its name and type, such as "@viewProj"
// for a float4x4 called viewProj; null when nothing fits well enough.
Json guessInput(const InputSlot& slot, const std::vector<PassSummary>& passes, size_t index);

// A shader to start a pass with, `name` used in its comments:
//   "mesh": draws the pass's mesh, lit, with a texture (what `gpuspy new` writes)
//   "image": draws over the whole picture what it reads from an earlier pass
std::string starterShader(const std::string& kind, const std::string& name);

// Changes a project file. Each change throws std::runtime_error with the
// file left as it was when it cannot be made.
class ProjectEditor {
public:
    explicit ProjectEditor(std::string file) : file_(std::move(file)) {}
    const std::string& file() const { return file_; }

    // The file as it is now.
    JsonText read() const;
    // Where pass `index` is in it: in "passes", or the top level when the
    // project is a single shader.
    static JsonText::Path passPath(const JsonText& text, size_t index);

    void setInput(size_t pass, const std::string& input, const Json& value);
    void clearInput(size_t pass, const std::string& input);
    // "shader", "mesh" and the like, on the pass itself.
    void setPassValue(size_t pass, const std::string& key, const Json& value);
    // "camera" or "model": where the pass gets it from, which is the top
    // level for a pass that has none of its own and a project that has one
    // there for every pass.
    void setPlaced(size_t pass, const std::string& what, const std::string& key, const Json& value);
    static JsonText::Path placedPath(const JsonText& text, size_t pass, const std::string& what);
    // Gives the pass the shader `shader` (as the project file writes it),
    // takes out the inputs `program`, that shader compiled, does not have,
    // and fills in by name those it has that are not set (guessInput).
    // `program` is null for a shader that does not compile: only the shader
    // changes then.
    void setShader(size_t pass, const std::string& shader, const ShaderProgram* program,
                   const std::vector<PassSummary>& passes, const Json& mesh = nullptr);
    // Fills in by name the inputs of the pass that are not set.
    void fillInputs(size_t pass, const ShaderProgram& program, const std::vector<PassSummary>& passes);
    // Adds a pass at the end. A project that is a single shader becomes a
    // list of passes, the first called "main".
    void addPass(const Json& pass);
    // Inputs of other passes that read the pass are taken out with it.
    void removePass(size_t pass);
    void movePass(size_t pass, int by);
    // What reads the pass is renamed with it.
    void renamePass(size_t pass, const std::string& name);

    // Several changes as one, for one entry in the undo list.
    void change(const std::string& what, const std::function<void(JsonText&)>& edit);

    // Puts the file back as it was before the last change made here. False
    // when there is none, or when the file was changed elsewhere since.
    bool undo();
    bool canUndo() const { return !history_.empty(); }
    // What the last change was, for the window to say.
    const std::string& lastChange() const { return last_; }

private:
    void write(const std::string& text);

    std::string file_;
    std::vector<std::pair<std::string, std::string>> history_; // what was changed, the text before
    std::string written_;                                      // what was written last
    std::string last_;
};

} // namespace gpuspy
