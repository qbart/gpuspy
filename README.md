# gpuspy

A code-driven playground for testing Slang shaders on Vulkan. You mark values
in the shader itself and gpuspy shows them as pictures and statistics, and
captures the frames you care about.

```slang
float3 n = normalize(input.normal);
WATCH(n);                       // a picture and min/max/mean of n
CAPTURE_IF(any(isnan(color)));  // capture the frame where this is true
```

## Build

Needs the Slang SDK (`SLANG_ROOT`), the Vulkan SDK (`VULKAN_SDK`), CMake and
Ninja. Everything else, including GLFW and Dear ImGui for the preview window,
comes with the sources and is compiled in. On Linux the window uses X11
(XWayland on a Wayland desktop).

```
make
```

builds a release binary in `build-release/` and copies it to `~/bin/gpuspy`
(`make build` skips the copy). Or run CMake yourself:

```
cmake -S . -B build -G Ninja
cmake --build build
```

## Use

```
gpuspy new     <directory>                     create a starter project there
gpuspy inspect <shader.slang | project.json>   list a shader's inputs and watches
gpuspy run     <project.json>                  render and write captures to gpuspy-out/
gpuspy live    <project.json>                  run again whenever a file changes
gpuspy view    <project.json>                  preview window with hot reload
```

A project file names the shader, the mesh it is drawn on (built-in, `.obj`,
`.gltf` or `.glb`) and where each shader input gets its value. It can also list
several passes, where a later pass reads the colour or depth of an earlier one.
See `examples/` for a single shader (`mesh`), an animated one with a capture
trigger (`pulse`) and two passes (`passes`).
