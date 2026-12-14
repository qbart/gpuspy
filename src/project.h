// A project file describes how to run shaders: one or more passes, each with
// its shader, the mesh it draws, a camera, and where every shader input gets
// its value from.
#pragma once
#include "renderer.h"

#include <string>
#include <vector>

namespace gpuspy {

struct InputBinding {
    std::string path;            // shader input, e.g. "camera.viewProj" or "albedoMap"
    std::string text;            // "@viewProj" (built-in value), a texture name or file,
                                 // or "<pass>.color" / "<pass>.depth" (output of an earlier pass)
    std::vector<double> numbers; // constant value, when `text` is empty
    bool srgb = true;            // image files only
};

struct Camera {
    float target[3] = {0, 0, 0};
    float distance = 3;
    float yaw = 30, pitch = 20; // degrees
    float fov = 45;             // vertical, degrees
    float nearPlane = 0.1f, farPlane = 100;
};

struct Model {
    float rotateY = 0; // degrees
    float spinY = 0;   // degrees per second
    float scale = 1;
    bool fit = true;   // mesh files only: centre the mesh and scale it to radius 1
};

// One draw of one shader on one mesh into its own colour and depth target.
struct Pass {
    std::string name = "main";
    std::string shader;          // resolved path
    std::string mesh = "sphere"; // a built-in mesh, or a file as written in the project
    std::string meshFile;        // resolved path when `mesh` is a file, else empty
    bool columnMajor = false;
    RenderSettings render;
    Camera camera;
    Model model;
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

// Names accepted after '@' in an input binding.
const std::vector<std::string>& builtinNames();

// Value of a built-in ("viewProj", "time", ...) for one frame, computed from
// the pass's camera, model and target size. Matrices are returned row by row.
// Throws for an unknown name.
std::vector<double> builtinValue(const Pass& pass, const FrameTime& time, const std::string& name);

// The pass's mesh: a built-in one, or its mesh file, fitted to the view
// unless model.fit is false. What was done to it is added to the mesh's notes.
MeshData loadPassMesh(const Pass& pass);

// Splits "<pass>.color" / "<pass>.depth" into the pass name and the output.
// Returns false for anything else.
bool parsePassOutput(const std::string& text, std::string& pass, bool& depth);

// The image file a texture input reads, or "" for a built-in texture.
std::string textureFile(const Project& project, const std::string& spec);

// `spec` is a built-in texture (white, black, checker, uv) or an image file,
// relative to the project directory.
TextureData loadTexture(const Project& project, const std::string& spec, bool srgb);

} // namespace gpuspy
