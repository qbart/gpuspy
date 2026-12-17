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
(XWayland on a Wayland desktop), on macOS Cocoa, with MoltenVK from the Vulkan
SDK as the Vulkan driver.

```
make
```

builds a release binary in `build-release/` and copies it to `~/bin/gpuspy`
(`make build` skips the copy; `make deps` compiles only the bundled GLFW, which
`make` otherwise does on the way). Or run CMake yourself:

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
gpuspy check   <project.json>                  compare GPU statistics and pictures with the CPU ones, and time a frame
```

In the window, the camera, the model and every number given in the project
file can be dragged in the right panel (Ctrl+click to type), and a right-drag
on the picture orbits the camera. Edits survive hot reloads but are not written
to the project file; "Copy as JSON" puts them on the clipboard in its format.

A project file names the shader, the mesh it is drawn on (built-in, `.obj`,
`.gltf` or `.glb`) and where each shader input gets its value. It can also list
several passes, where a later pass reads the colour or depth of an earlier one.
See `examples/` for a single shader (`mesh`), an animated one with a capture
trigger (`pulse`), two passes (`passes`), the kinds of input values (`inputs`)
and watches in the vertex shader (`vertex`).

### Watches

`WATCH(x)`, `WATCH_AS("name", x)` and `CAPTURE_IF(condition)` work in the
fragment shader, in the vertex shader and in the functions they call, on
floats, ints, uints and bools and vectors of them.

Every watch is a picture with one value per pixel:

- In the fragment shader, a pixel has the value of the fragment visible there.
- In the vertex shader, a pixel has what the vertex shader would hand to the
  fragment shader: a float blended across the triangle, an int, uint or bool
  as the triangle's first vertex had it. Vertices of triangles that are hidden,
  culled or outside the picture are not seen, so a `CAPTURE_IF` there does not
  fire for them. Each watch takes two of the vertex shader's outputs, of which
  a device has 16 to 32 in all; gpuspy says so when they run out.
- In a loop the last pass through it wins, and a watch in a branch has a value
  only where the branch ran.

`gpuspy inspect` lists the watches of a shader and marks those in the vertex
shader.

### Inputs

Each entry under `"inputs"` in the project file gives one shader input its
value. `gpuspy inspect` lists the inputs a shader has.

| Written as | What the shader gets |
|---|---|
| `0.5`, `[1.0, 0.95, 0.9, 1.0]` | Those numbers. A matrix is written row by row. |
| `"@time"` | A value gpuspy computes every frame: `@time`, `@deltaTime`, `@frame`, `@resolution`, `@model`, `@view`, `@proj`, `@viewProj`, `@modelViewProj`, `@cameraPosition`. With several passes, `"@shadow.viewProj"` is that of the pass `shadow`. |
| `"=sin(time * 2) * 0.5 + 0.5"` | A formula, worked out every frame. In a list, each component can be a number or a formula: `["=cos(time)", "=sin(time)", 0]`. |
| `"#ff8800"`, `"#ff8800cc"` | A colour as an image editor shows it, for a `float3` or `float4`. The shader gets linear values, the alpha unchanged. |
| `"checker"` | A built-in texture: `white`, `black`, `checker` or `uv`. |
| `"wood.png"` | An image file, relative to the project file. |
| `"#ff8800"` on a texture | A texture of that one colour. |
| `{ "gradient": ["#000000", "#ff8800", "#ffffff"] }` | A texture 256 pixels wide that runs through the colours from left to right, evenly spaced. |
| `"scene.color"`, `"scene.depth"` | What the pass `scene`, listed earlier, drew. |
| `"clamp"`, `"repeat"` on a `SamplerState` | How that sampler treats coordinates outside 0..1. It repeats unless told otherwise. |

A formula can use `time` (seconds), `deltaTime`, `frame`, `width` and `height`
(of the pass's target) and `pi`, the operators `+ - * / %` and the functions
`sin cos tan asin acos atan atan2 sqrt pow exp log abs sign floor ceil round
frac fract fmod mod min max clamp saturate lerp mix step smoothstep`.

A texture can also be written as an object to say more about it:

```json
"rampMap": { "texture": "ramp.png", "srgb": false, "wrap": "clamp" }
```

`"srgb": false` is for images that hold data rather than colours (normal maps,
masks); it works for gradients too. `"wrap"` is `repeat` or `clamp` and applies
to a `Sampler2D`; gradients clamp unless told otherwise. A `Texture2D` wraps
the way the `SamplerState` it is sampled with does, so set it there.

In the window, numbers and colours can be edited; formulas and computed values
are shown as they reach the shader.
