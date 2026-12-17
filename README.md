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
A pass can also run a compute shader instead of drawing a mesh.
See `examples/` for a single shader (`mesh`), an animated one with a capture
trigger (`pulse`), two passes (`passes`), the kinds of input values (`inputs`),
watches in the vertex shader (`vertex`), a compute shader (`compute`) and
water on a plane made to measure (`water`).

### Meshes

`"mesh"` says what a pass draws: a built-in shape by name, a `.obj`, `.gltf` or
`.glb` file, or a shape with what to make it of:

```json
"mesh": "sphere"
"mesh": "models/teapot.glb"
"mesh": { "shape": "plane", "size": [30, 30], "segments": 300, "uvScale": 10 }
```

| Shape | What it is | `size` | `segments` |
|---|---|---|---|
| `plane` | Flat on the ground, facing up. | Along x and z, 2 each. | Along x and z, 1 each. |
| `quad` | The same standing up, facing +Z. | Along x and y, 2 each. | Along x and y, 1 each. |
| `cube` | Six faces, each with the whole texture. | Along x, y and z, 2 each. | Along x, y and z, 1 each. |
| `sphere` | Has a `radius` (1) instead of a size. | | Around it and from pole to pole, 64 and 32. |
| `fullscreen` | One triangle covering the picture, already in clip space. | | |

- `size` and `segments` take one number for every direction or a list with one
  for each: `"size": 4`, `"size": [4, 1, 2]`. One number of segments for a
  sphere goes around it, and half as many from pole to pole.
- A shader that moves vertices needs segments to move: a plane of 1 segment
  has 4 vertices. A shape can have up to 4 million.
- `"uvScale"` multiplies the texture coordinates, so `4` repeats a texture four
  times across a face and `[4, 1]` only along u. Whether a texture repeats or
  stops at its edge is set on its input, see below.
- Every shape is centred on the origin and has `position`, `normal`, `uv`,
  `tangent` and `color` for the vertex shader's inputs. uv (0,0) is the
  top-left of a face; on a plane u runs along +X and v along +Z.

`"model"` puts the mesh in the scene, and `@model` gives the shader the
matrix: `"scale"`, then `"rotate": [x, y, z]` in degrees, then `"rotateY"` and
`"spinY"` (degrees, and degrees per second) about the vertical, then
`"position": [x, y, z]`. A mesh file is first centred and scaled to the size
of the default shapes unless the model says `"fit": false`.

Textures are inputs like any other, see below. Changing the mesh in the
project file reloads it in the window; it cannot be edited there.

### Watches

`WATCH(x)`, `WATCH_AS("name", x)` and `CAPTURE_IF(condition)` work in the
fragment shader, in the vertex shader, in a compute shader and in the
functions they call, on floats, ints, uints and bools and vectors of them.

Every watch is a picture with one value per pixel:

- In the fragment shader, a pixel has the value of the fragment visible there.
- In the vertex shader, a pixel has what the vertex shader would hand to the
  fragment shader: a float blended across the triangle, an int, uint or bool
  as the triangle's first vertex had it. Vertices of triangles that are hidden,
  culled or outside the picture are not seen, so a `CAPTURE_IF` there does not
  fire for them. Each watch takes two of the vertex shader's outputs, of which
  a device has 16 to 32 in all; gpuspy says so when they run out.
- In a compute shader, a pixel is a cell of the grid the shader runs over (see
  below) and has the value of the thread whose id has that x and y.
- In a loop the last pass through it wins, and a watch in a branch has a value
  only where the branch ran.

`gpuspy inspect` lists the watches of a shader and marks those in the vertex
shader.

### Compute shaders

A pass whose shader has a `[shader("compute")]` entry point, and no vertex or
fragment one, runs that instead of drawing a mesh:

```slang
struct Params { float2 resolution; };
ConstantBuffer<Params> params;   // "params.resolution": "@resolution"
RWTexture2D<float4> result;      // the pass's picture

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    float2 uv = (float2(id.xy) + 0.5) / params.resolution;
    WATCH(uv);
    result[id.xy] = float4(uv, 0, 1);
}
```

- The shader runs one thread for every cell of the pass's `"size"`, in as many
  whole groups as that takes: `id.xy` is the cell. With a size that is no
  multiple of the group size, the last groups reach past the edge; return
  early there, as `examples/compute` does. Their watches are dropped anyway.
- The `RWTexture2D` of floats the shader declares is the pass's picture. It
  starts every frame as the `"clearColor"`, and later passes read it as
  `"<pass>.color"`. It is `rgba32f` unless the project says
  `"colorFormat": "rgba8"` or the shader gives it a `[format("rgba8")]`. A
  pass has one such image, and no depth.
- Values, textures and samplers get their inputs like in any other shader
  (sample textures with `SampleLevel`; plain `Sample` is only valid in a
  fragment shader). `"mesh"`, `"camera"`, `"model"` and `"cull"` mean nothing
  to it.
- Nothing is kept from one frame to the next: every frame starts from the
  inputs alone, like everywhere in gpuspy.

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
