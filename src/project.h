// A project file describes how to run shaders: one or more passes, each with
// its shader, the mesh it draws, a camera, and where every shader input gets
// its value from.
#pragma once
#include "formula.h"
#include "renderer.h"
#include "vecmath.h"

#include <string>
#include <vector>

namespace gpuspy {

// A colour written as "#rgb", "#rrggbb" or "#rrggbbaa", the way an image
// editor shows it: sRGB, 8 bits per channel.
struct HexColour {
    uint8_t rgba[4] = {0, 0, 0, 255};
    bool hasAlpha = false; // the text gave an alpha

    std::string text() const; // "#rrggbb", or "#rrggbbaa" when it has an alpha
    // What a shader computes with: linear red, green and blue, then alpha.
    std::vector<double> linear() const;
};

// False when `text` is not a colour written that way.
bool parseHexColour(const std::string& text, HexColour& out);

// The sRGB transfer curve, both ways, for values from 0 to 1.
double srgbToLinear(double v);
double linearToSrgb(double v);

// Where the mesh is put: scaled, turned by `rotate`, then about the vertical
// by `rotateY` and `spinY`, then moved to `position`.
struct Model {
    float position[3] = {0, 0, 0};
    float rotate[3] = {0, 0, 0}; // degrees about x, then y, then z
    float rotateY = 0;           // degrees
    float spinY = 0;             // degrees per second
    float scale = 1;
    bool fit = true;   // mesh files only: centre the mesh and scale it to radius 1
};

// A mesh and where it is put.
struct Placed {
    std::string mesh = "sphere"; // what the mesh is called in messages: the built-in shape
                                 // with what was set about it, or the file as written
    MeshShape shape;             // the built-in shape, when the mesh is no file
    std::string meshFile;        // resolved path when the mesh is a file, else empty
    Model model;
    // "mesh" as a list: several meshes, each put in place by its own model
    // and made into one mesh, each vertex knowing which it came from (the
    // "object" attribute). `shape` and `meshFile` are then unused.
    std::vector<Placed> objects;
};

// Every mesh file a mesh is made from: its own, or those of its objects.
void meshFilesOf(const Placed& placed, std::vector<std::string>& files);

// One of the things the rays of a shader can hit.
struct RayObject {
    std::string from; // "@mesh": the mesh of the pass itself, where its model puts it;
                      // "<pass>.mesh": that of another pass; empty: `own`
    Placed own;       // a mesh that is there for the rays alone
    // With shaders that trace rays: the closest hit and the any hit shader
    // that run for it, by the names of their entry points. Empty: the first
    // closest hit shader of the file, and no any hit shader.
    std::string hit, anyHit;
    std::string describe() const { return from.empty() ? own.mesh : from; }
};

// What a project file gives one shader input. One of:
//   numbers   a constant, some of its components possibly formulas
//   colour    "#rrggbb": a value, or a texture of that one colour
//   gradient  a texture that runs through the colours from left to right
//   objects   what rays can hit, for a RaytracingAccelerationStructure
//   text      everything else, see below
struct InputBinding {
    std::string path;            // shader input, e.g. "camera.viewProj" or "albedoMap"
    std::string text;            // "@viewProj" (built-in value), a texture name or file,
                                 // "<pass>.color" / "<pass>.depth" (output of an earlier pass),
                                 // or "repeat" / "clamp" for a SamplerState
    std::vector<double> numbers;
    std::vector<Formula> formulas; // as long as `numbers` if any component is a formula;
                                   // components without one are empty here
    bool isColour = false;
    HexColour colour;
    std::vector<HexColour> gradient;
    std::vector<RayObject> objects;
    bool srgb = true;              // textures: the image holds sRGB colours
    Wrap wrap = Wrap::Repeat;      // textures: what sampling outside 0..1 gives
    bool wrapGiven = false;        // the project file says so itself

    bool isTexture() const { return !text.empty() || isColour || !gradient.empty(); }
    // The value as the project file writes it, for messages and the window.
    std::string describe() const;
};

struct Camera {
    float target[3] = {0, 0, 0};
    float distance = 3;
    float yaw = 30, pitch = 20; // degrees
    float fov = 45;             // vertical, degrees
    float nearPlane = 0.1f, farPlane = 100;
};

// One draw of one shader on one mesh into its own colour and depth target.
struct Pass : Placed {
    std::string name = "main";
    std::string shader;          // resolved path
    bool columnMajor = false;
    uint32_t meshletVertices = 0;    // the most a meshlet of the mesh holds; 0: what the pass's mesh
    uint32_t meshletTriangles = 0;   // shader hands on at a time, or 64 and 124 without one
    uint32_t meshGroups = 0;         // groups a mesh shader pass starts; 0: enough for every meshlet
    std::string shapeWatch;          // the watch whose value the mesh is drawn at; empty: where the shader puts it
    RenderSettings render;
    Camera camera;
    // What a shape is seen with: the pass's camera until the window turns it,
    // which leaves the camera the shader is given where it is.
    Camera shapeCamera;
    // Whether the pass sets "camera" or "model" itself; one that does not
    // shares the project's with every other such pass.
    bool ownCamera = false, ownModel = false;
    std::vector<InputBinding> inputs;
};

struct Project {
    std::string file;
    std::string directory;
    std::vector<Pass> passes; // in the order they run; never empty
    bool hasPassList = false; // written with "passes" rather than as a single shader
    uint32_t frames = 1;
    float fps = 60;

    const Pass* findPass(const std::string& name) const;
};

struct FrameTime {
    uint32_t frame = 0;
    float time = 0;
    float deltaTime = 0;
};

// Throws std::runtime_error with a message naming the file and the problem.
Project loadProject(const std::string& path);

// What a camera sees of a picture that is `width` by `height`: its projection
// times its view matrix, row by row.
std::vector<double> viewProjOf(const Camera& camera, uint32_t width, uint32_t height);

// Names accepted after '@' in an input binding.
const std::vector<std::string>& builtinNames();

// Value of a built-in ("viewProj", "time", ...) for one frame, computed from
// the pass's camera, model and target size. Matrices are returned row by row.
// Throws for an unknown name.
std::vector<double> builtinValue(const Pass& pass, const FrameTime& time, const std::string& name);

// The mesh of a pass, or one placed for rays: a built-in one, or its mesh
// file, fitted to the view unless model.fit is false. What was done to it is
// added to the mesh's notes.
MeshData loadPassMesh(const Placed& placed);

// Where a mesh is at a time: its model matrix.
Mat4 modelMatrix(const Placed& placed, const FrameTime& time);

// Splits "@mesh" / "<pass>.mesh" into the pass name, which is empty for the
// pass itself. Returns false for anything else.
bool parsePassMesh(const std::string& text, std::string& pass);

// Splits "<pass>.color" / "<pass>.depth" into the pass name and the output.
// Returns false for anything else.
bool parsePassOutput(const std::string& text, std::string& pass, bool& depth);

// The image file a texture input reads, or "" when it reads none (a built-in
// texture, a colour, a gradient).
std::string textureFile(const Project& project, const InputBinding& input);

// The pixels of a texture input that is not the output of another pass: a
// built-in texture (white, black, checker, uv), an image file relative to the
// project directory, one colour, or a gradient.
TextureData loadTexture(const Project& project, const InputBinding& input);

} // namespace gpuspy
