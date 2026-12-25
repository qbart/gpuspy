# gpuspy

**See inside your shaders.** gpuspy is a playground for
[Slang](https://shader-slang.org) shaders on Vulkan that you drive from code:
mark a value in the shader, and gpuspy shows it as a picture with its minimum,
maximum and mean, reads it under the mouse, and captures the frames you care
about.

![The gpuspy window showing a water shader: the watches of the vertex and the fragment shader on the left, the picture in the middle, the values at the pixel under the mouse on the right](docs/window-water.png)

```slang
float3 n = normalize(input.normal);
WATCH(n);                       // a picture and min/max/mean of n
CAPTURE_IF(any(isnan(color)));  // capture the frame where this is true
```

- **Watch anything.** `WATCH(x)` works in vertex, domain, geometry, mesh,
  fragment and compute shaders, in the shaders that trace rays, and in the
  functions they call, on floats, ints, uints, bools and vectors of them.
- **See the mesh at every step.** A position watched with `WATCH_SHAPE` is
  shown as the mesh drawn where it puts it: one picture of the shape after
  each calculation, in vertex, domain, geometry and mesh shaders.
- **More than two stages.** A hull and a domain shader, a geometry shader, or
  both, between the vertex and the fragment shader; a mesh shader with a task
  shader in their place; rays traced inside a fragment or compute shader, or
  by ray generation, hit and miss shaders, against meshes the project file
  lists.
- **A project is two text files.** A `.slang` shader and a `.json` file that
  says what to draw it on and where each input comes from: numbers, formulas,
  colours, textures, gradients, the output of another pass.
- **A window, or none.** `gpuspy view` plays the project and reloads when a
  file changes. `gpuspy run` renders without a window and writes statistics,
  pictures and `.npy` arrays for scripts and tests.
- **Catch the bad frame.** On a frame where a `CAPTURE_IF(condition)` is true
  for any pixel, the window pauses and `gpuspy run` writes the frame out.

## Contents

- [A look around](#a-look-around)
- [Examples](#examples)
- [Build](#build)
- [Releases](#releases)
- [Start](#start)
- [The window](#the-window)
- [Editing in the window](#editing-in-the-window)
- [Without a window](#without-a-window)
- [The project file](#the-project-file)
- [Watches](#watches)
- [Shapes](#shapes)
- [Meshes](#meshes)
- [Inputs](#inputs)
- [Several passes](#several-passes)
- [Tessellation](#tessellation)
- [Geometry shaders](#geometry-shaders)
- [Mesh shaders](#mesh-shaders)
- [Ray queries](#ray-queries)
- [Ray tracing shaders](#ray-tracing-shaders)
- [Compute shaders](#compute-shaders)

## A look around

A watch is a picture of one value. Here the vertex shader's `ring`, an `int`,
is selected: every triangle shows what its first vertex had, and the mouse
reads the value, and every other watch, at one pixel.

![A watch of an int in the vertex shader shown as the main picture, with the value under the mouse](docs/window-vertex.png)

A position watched with `WATCH_SHAPE` is shown as a shape: the mesh drawn
where that watch puts it. `examples/transforms` skews a cube and then squashes
it, and watches the position after each step, so there is a picture of the
cube, of the skewed cube and of the squashed one:

![A cube, the cube skewed, and the skewed cube squashed](docs/shapes-transforms.png)

In the window they are the pictures of the three watches. The selected one can
be looked around, and the mouse reads where the point under it is after every
step.

![The window with the three shapes in the list on the left, the skewed cube in the middle and the values under the mouse on the right](docs/window-transforms.png)

## Examples

Each is a folder under [`examples/`](examples) with a project file to open:
`gpuspy view examples/water/water.json`.

| [mesh](examples/mesh) | [pulse](examples/pulse) | [passes](examples/passes) | [inputs](examples/inputs) |
|:---:|:---:|:---:|:---:|
| ![mesh](docs/example-mesh.png) | ![pulse](docs/example-pulse.png) | ![passes](docs/example-passes.png) | ![inputs](docs/example-inputs.png) |
| A lit, textured sphere: the place to start. | An animation with a `CAPTURE_IF`. | Two passes: a scene, then an outline from its colour and depth. | Formulas, hex colours and gradients as inputs. |

| [vertex](examples/vertex) | [transforms](examples/transforms) | [compute](examples/compute) | [water](examples/water) |
|:---:|:---:|:---:|:---:|
| ![vertex](docs/example-vertex.png) | ![transforms](docs/example-transforms.png) | ![compute](docs/example-compute.png) | ![water](docs/example-water.png) |
| Watches in the vertex shader. | A cube skewed, then squashed, with the shape after each step. | A compute shader whose picture a second pass reads. | Waves on a plane of 300 by 300 segments, with a ripple texture. |

| [tessellation](examples/tessellation) | [geometry](examples/geometry) | [meshlets](examples/meshlets) |
|:---:|:---:|:---:|
| ![tessellation](docs/example-tessellation.png) | ![geometry](docs/example-geometry.png) | ![meshlets](docs/example-meshlets.png) |
| A hull and a domain shader cut 128 triangles finer near the camera. | A geometry shader moves the triangles of a sphere apart. | A mesh shader draws a sphere in meshlets; a task shader leaves some out. |

| [rays](examples/rays) | [raytracing](examples/raytracing) | [toon](examples/toon) | [objects](examples/objects) |
|:---:|:---:|:---:|:---:|
| ![rays](docs/example-rays.png) | ![raytracing](docs/example-raytracing.png) | ![toon](docs/example-toon.png) | ![objects](docs/example-objects.png) |
| A fragment shader that traces rays: shadows and a mirror. | Ray generation, miss, closest hit and any hit shaders: a mirror ball and a cube with holes. | The Utah teapot as a cartoon in seven passes: a shadow map, banded light, outlines and a glow, with watches on each step. | Three objects in one pass, each placed on its own; the shader colours them by their `object` number. |

## Build

Needs the Slang SDK (`SLANG_ROOT`), the Vulkan SDK (`VULKAN_SDK`), CMake and
Ninja. Everything else, including GLFW and Dear ImGui for the window, comes
with the sources and is compiled in. On Linux the window uses X11 (XWayland on
a Wayland desktop), on macOS Cocoa, with MoltenVK from the Vulkan SDK as the
Vulkan driver, and on Windows Win32.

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

## Releases

A tag like `v1.2.3` on GitHub builds gpuspy for three systems, all 64-bit, and
puts one archive for each on a release of that tag:

| Archive | For | Needs |
|---|---|---|
| `gpuspy-<version>-linux-x86_64.tar.gz` | Linux on x86-64 with glibc 2.38 or newer: Ubuntu 24.04, Debian 13, Fedora 40. | A Vulkan driver, and X11 or XWayland for the window. |
| `gpuspy-<version>-windows-x86_64.zip` | Windows on x86-64. | A Vulkan driver, which comes with the graphics driver. |
| `gpuspy-<version>-macos-arm64.tar.gz` | macOS on Apple Silicon. | Nothing: MoltenVK is in the archive. |

Unpack one anywhere and start `gpuspy` in it:

```
cd gpuspy-v1.2.3-linux-x86_64
./gpuspy view examples/transforms/transforms.json
```

The folder has the program, its `shaders/`, the `examples/`, this README and
the libraries of the Slang compiler, and can be moved as a whole. No SDK has
to be installed. `gpuspy --version` says which release it is, and which Slang it has.

- **macOS** marks what a browser downloads as not to be trusted, and the
  program is not signed by a developer account. Once, after unpacking:
  `xattr -dr com.apple.quarantine gpuspy-v1.2.3-macos-arm64`. Slang's library
  for macOS is built for macOS 26, so an older macOS may not load it. With a
  Vulkan SDK installed its Vulkan library is used; MoltenVK from the archive
  is for a Mac without one.
- **`--validate`** needs the Vulkan validation layer, which is in the Vulkan
  SDK and not in the archive.

To make a release:

```
make release VERSION=v1.2.3
```

tags the commit you are on and pushes it to `main`, with the tag, on every
remote that `git remote` lists. It refuses while there are changes that are
not committed or when the tag is already there. On the GitHub remote the tag
starts `.github/workflows/release.yml`, which runs `scripts/package.sh` on
Linux, Windows and macOS and then makes the release. A push to `main` that
changes the sources, and a run started by hand under Actions, only build, so
that a change that does not build on one of the three shows before a tag.

`make package` (or `scripts/package.sh <version> <folder>`) makes the archive
for the machine it runs on, the same way: it downloads Slang, the Vulkan
headers and volk, builds, and starts the packaged program once to see that it
compiles a shader from where it is.

## Start

```
gpuspy new waves                 # writes waves/waves.slang and waves/waves.json
gpuspy view waves/waves.json     # opens the window; edit either file and it reloads
```

| Command | What it does |
|---|---|
| `gpuspy new <directory>` | Creates a starter project there: a shader and its project file. |
| `gpuspy inspect <shader.slang \| project.json>` | Lists the inputs a shader needs and the values it watches. |
| `gpuspy view <project.json>` | Opens the window. |
| `gpuspy run <project.json>` | Renders the project and writes the captures to `gpuspy-out/`. |
| `gpuspy live <project.json>` | Like `run`, again whenever a file of the project changes. |
| `gpuspy check <project.json>` | Compares what the GPU reports with the same computed on the CPU and times a frame. For trying a new GPU or driver. |

Options: `--out <dir>` for where captures go, `--frames <n>` for `run` and
`live`, `--device <name>` to pick a Vulkan device by part of its name,
`--validate` for the Vulkan validation layer, and `--scale <n>` for the size
of the window's interface.

## The window

- **Left:** the render passes in the order they run. Each has the picture it
  draws, then its watches under the shader stage they are in. Passes and
  stages fold. Click a tile to make it the main picture.
- **Middle:** the selected picture, always fitted to the space, as a view of
  the scene rather than an image to move around: a left- or right-drag
  orbits the camera, a middle-drag slides it, the wheel moves it closer or
  further, and a click keeps the pixel. A watch has a range that says which
  values are black and which are white.
- **Right:** every watch at the pixel under the mouse (click the picture to
  keep the pixel while the frames play, `Esc` to let go), then the camera, the model
  and the inputs, then what was loaded and how long a frame takes.

With **Fill** ticked, which it is at first, the final picture is drawn as
large as the middle of the window instead of at the project's `"size"`, and so
is every pass that has that size. A pass of 2, 4, ½, ¼ or ⅛ times that size
(one drawn larger to be averaged down, a glow drawn smaller) keeps that ratio.
Passes of another size, such as a shadow map, keep theirs. The choice is
remembered, and `gpuspy run` always uses the project's size.

**Wire** (or `W`) draws the edges of the triangles instead of filling them, in
every pass that draws a mesh. `"wireframe": true` in the project file does the
same for `gpuspy run`.

A position watched with `WATCH_SHAPE` is shown as a shape, the mesh drawn
where the watch puts it; **Shape** switches such a watch between that and its
values, and can make a shape of another watch, see [Shapes](#shapes).

The camera, the model and every number or colour given in the project file can
be changed in the right panel (drag, or Ctrl+click to type), or with the
mouse on the picture. Passes that take the project's camera and model, rather
than setting their own, move together, so a pass that only draws normals for
outlines stays in step with the colours. Edits survive reloads; **Save**
writes them into the project file, and `Copy as JSON` puts them on the clipboard in its
format.

`Z` is zen: only the selected picture, over the whole window, drawn at that
size with **Fill**; `Z` or `Esc` brings the panels back.

`Space` plays and pauses, the arrow keys step a frame, `Home` goes back to the
first, `Ctrl+S` saves a capture of the frame on screen, `Ctrl+Z` undoes the
last change the window made to the project file, `Ctrl +` and `Ctrl -` change
the size of the interface, `Ctrl 0` sets it back to the desktop's, and
`Ctrl+Q` quits.

## Editing in the window

The project file does not have to be written by hand: the window writes it.

![The window with a third pass, tone, added after the passes example: on the right its name, shader and mesh, and the list of what its texture input can read, with the pictures and depths of the two passes before it](docs/window-editor.png)

For the pass being looked at, the right panel has:

- **Pass:** its name, its shader and its mesh, each picked from a list of
  the `.slang` and mesh files in the project's folder and the built-in
  shapes. *A new shader* writes one from a starter, named after the pass:
  one that draws the mesh, or one that reads an earlier pass. **Move up**,
  **Move down** and **Remove** change the order of the passes.
- **Inputs:** every input of the shader, set or not, and where it gets its
  value. The list offers what fits the input's type: `@viewProj` and the
  other matrices for a `float4x4`, `@time` or a formula for a `float`,
  numbers or a colour, the pictures and depths of earlier passes, the
  built-in textures and the images in the folder for a texture. *type a
  value...* takes anything the [project file](#the-project-file) can say.
  **Fill in by name** gives the inputs that are not set what their names
  suggest: `viewProj` gets `@viewProj`, `time` gets `@time`, and `source`
  the picture of the pass before.

**Add a pass**, under the list of passes, adds one after the last: with a new
shader that draws the mesh, a new one that reads the pass before, or a shader
already in the folder. Its inputs are filled in by name, so a pass that reads
the one before shows it at once. A project that has one shader becomes a list
of passes, the first called `main`. Renaming a pass renames what reads it, and
removing one takes out the inputs that read it.

Each choice is written to the project file at once, and the window reloads it
as after any other change. Only what changed is rewritten: the comments, the
order and the layout of the rest stay as they were, so the file can be edited
in the window and by hand in turn. **Undo** in the toolbar, or `Ctrl+Z`, puts
the file back as it was before the last change the window made.

## Without a window

`gpuspy run` renders every frame and writes the last one out with its
statistics. A frame on which a `CAPTURE_IF` fires is written out too, into a
folder of its own (`trigger_frame_0051/`).

```
$ gpuspy run examples/water/water.json
...
frame 239 (t=3.983s) -> gpuspy-out
  line  stage    watch                    type      pixels  min                          max                          mean                         nan/inf
  103   vertex   height                   float     275783  -0.3089                      0.304                        -0.03016                     0/0
  104   vertex   pulled sideways          float2    275783  -0.2079 -0.1291              0.1984 0.1255                -0.0383 -0.02291             0/0
  130   fragment normal                   float3    275783  -0.6441 0.7475 -0.5357       0.6307 1 0.591               0.06414 0.9643 0.06598       0/0
  135   fragment fresnel                  float     275783  0.0201                       1                            0.1396                       0/0
  143   fragment glint                    float     275783  0                            0.9995                       0.01154                      0/0
  146   fragment foam                     float     275783  0                            1                            0.03594                      0/0
  151   fragment if any(isnan(color))     bool      275783  0                            0                            0                            0/0
per-frame statistics -> gpuspy-out/timeline.csv
```

| File | What is in it |
|---|---|
| `color.png` | The picture the pass drew (`color.npy` too when it is `rgba32f`). |
| `watch_<name>.png`, `.npy` | Each watch as a picture and as the exact values. |
| `capture.json` | Which frame it is, why it was captured, and the statistics of every watch. |
| `timeline.csv` | The statistics of every watch on every frame. |

With several passes each pass gets a folder of its own. `gpuspy live` does the
same every time a file changes, which suits an editor on one side and a
terminal on the other.

## The project file

JSON, with comments allowed. This one is shortened from `examples/water`:

```json
{
  "shader": "water.slang",
  "size": [768, 512],
  "mesh": { "shape": "plane", "size": [30, 30], "segments": 300, "uvScale": 10 },
  "camera": { "distance": 10, "yaw": 25, "pitch": 16 },
  "frames": 240,

  "inputs": {
    "scene.viewProj": "@viewProj",
    "scene.time": "@time",
    "water.waveHeight": 0.16,
    "water.sunColour": "#fff0cc",
    "ripples": { "texture": "ripples.png", "srgb": false },
    "skyRamp": { "gradient": ["#cfe3f4", "#7fb2e3", "#2f6fb8"] }
  }
}
```

| Key | What it sets | Without it |
|---|---|---|
| `"shader"` | The `.slang` file, relative to the project file: a vertex and a fragment shader, with a hull and a domain shader for [tessellation](#tessellation) or a [mesh shader](#mesh-shaders) in place of the vertex shader; or a [compute shader](#compute-shaders); or [shaders that trace rays](#ray-tracing-shaders). | Required. |
| `"size"` | Width and height of the picture. | `[512, 512]` |
| `"mesh"` | What is drawn, see [Meshes](#meshes). | `"sphere"` |
| `"camera"` | `target`, `distance`, `yaw`, `pitch`, `fov` (degrees), `near`, `far`. | 3 away, yaw 30, pitch 20, fov 45 |
| `"model"` | Where the mesh is put, see [Meshes](#meshes). | At the origin, as made. |
| `"inputs"` | A value for each shader input, see [Inputs](#inputs). | |
| `"vertex"` | Which mesh attribute a vertex input gets, when its name does not say: `{ "inPos": "position" }`. | Matched by name or semantic. |
| `"clearColor"` | What the picture starts as. | `[0, 0, 0, 1]` |
| `"colorFormat"` | `rgba8`, `rgba8_srgb` or `rgba32f`. | `rgba8_srgb` |
| `"cull"` | `back`, `front` or `none`. | `back` |
| `"wireframe"` | `true` draws the edges of the triangles instead of filling them. | `false` |
| `"shape"` | The name of a watch: the pass itself draws the mesh where that watch puts it, see [Shapes](#shapes). | Where the shader puts it. |
| `"meshlets"`, `"groups"` | How the mesh is cut up for a [mesh shader](#mesh-shaders), and how many groups of it a draw starts. | As the mesh shader needs. |
| `"rayDepth"` | How deep rays go with [shaders that trace rays](#ray-tracing-shaders): 1 when only the ray generation shader traces, 2 when what its rays hit traces more, and so on. | 3, or as deep as the device goes |
| `"matrixLayout"` | `row` or `column`: how matrices are laid out in the shader's buffers. | `row` |
| `"frames"`, `"fps"` | How many frames the project has, and how fast they play. | 1 frame, 60 a second |
| `"passes"` | Several passes instead of one shader, see [Several passes](#several-passes). | |

`gpuspy inspect` on a shader or a project lists the inputs to fill in.

## Watches

`WATCH(x)`, `WATCH_AS("name", x)` and `CAPTURE_IF(condition)` (and
`WATCH_SHAPE` for positions, see [Shapes](#shapes)) work in the
fragment shader, in the vertex shader, in the domain shader, in the geometry
shader, in a compute shader and in the functions they call, on floats, ints, uints and bools and
vectors of them.

Every watch is a picture with one value per pixel:

- In the fragment shader, a pixel has the value of the fragment visible there.
- In the vertex shader, a pixel has what the vertex shader would hand to the
  fragment shader: a float blended across the triangle, an int, uint or bool
  as the triangle's first vertex had it. Vertices of triangles that are hidden,
  culled or outside the picture are not seen, so a `CAPTURE_IF` there does not
  fire for them. Each watch takes two of the vertex shader's outputs, of which
  a device has 16 to 32 in all; gpuspy says so when they run out.
- With [tessellation](#tessellation), the domain shader takes the vertex
  shader's place in this: its watches are the ones carried to the pixels, and
  the triangles are the small ones it is run for. With a
  [geometry shader](#geometry-shaders) it is that one, and the triangles are
  those it appends.
- In a compute shader, a pixel is a cell of the grid the shader runs over (see
  below) and has the value of the thread whose id has that x and y.
- In a loop the last pass through it wins, and a watch in a branch has a value
  only where the branch ran.

`gpuspy inspect` lists the watches of a shader with the stage each is in. The
window groups them by render pass and by stage, and the table `gpuspy run`
prints has a `stage` column.

## Shapes

A watch shows its values on the mesh as the shader drew it, so three positions
watched on the way through a vertex shader would be three pictures of the same
outline in different colours. `WATCH_SHAPE` says that a value is a position,
and gpuspy then also draws the mesh *where the watch puts it*:

```slang
float3 p = input.position;
WATCH_SHAPE_AS("1 cube", p);        // a picture of the cube

p.x += p.y * deform.skew;
WATCH_SHAPE_AS("2 skewed", p);      // a picture of the cube, skewed

p.y *= deform.squash;
WATCH_SHAPE_AS("3 squashed", p);    // a picture of the skewed cube, squashed
```

`WATCH_SHAPE(x)` and `WATCH_SHAPE_AS("name", x)` take a `float2`, `float3` or
`float4` and are watches like `WATCH` and `WATCH_AS` in every other way. The
shader runs as it is written; for the picture of a shape each vertex is then
put where that watch had it instead of at the shader's `SV_Position`, seen
with the pass's camera and coloured by the fragment shader.

- **In the window** the picture of such a watch is its shape. **Shape**, above
  the picture, switches the selected watch to its values and back, and makes
  a shape of a `float2`, `float3` or `float4` that was watched with plain
  `WATCH`. While a shape is selected the mouse reads every watch at the point
  of the shape it is over, and a drag looks around the shape without
  moving the camera the shader is given; a drag on any other picture
  moves that camera, and the view of the shapes with it.
- **`gpuspy run`** writes `shape_<watch>.png` next to `watch_<watch>.png`.
- **`"shape": "2 skewed"`** in the project file makes the pass itself draw
  that shape: its colour, its watches and what later passes read of it.
- **`gpuspy inspect`** marks them: `(vertex shader, a shape)`.
- **The order** is written above each shape in the window: `step 2 of 3 ·
  transforms.slang:45`, the steps being the `WATCH_SHAPE`s of the pass in the
  order of their lines. The file is the pass's shader, also for a watch in a
  file that one includes.

Where it works, which is the last shader before the fragment shader:

| In | The mesh is drawn | Example |
|---|---|---|
| a vertex shader | with each vertex where the watch had it. | [transforms](examples/transforms), [vertex](examples/vertex) |
| a domain shader | the same, for the vertices the tessellator made. | [tessellation](examples/tessellation) |
| a geometry shader | with each vertex where the watch had it when the vertex was appended. | [geometry](examples/geometry) |
| a mesh shader | with the vertices it names: `WATCH_SHAPE_AT(v, x)` and `WATCH_SHAPE_AT_AS(v, "name", x)` say that `x` is the position of the shader's vertex number `v`. | [meshlets](examples/meshlets) |

```slang
for (uint v = 0; v < meshlet.vertexCount; v++)
{
    float3 world = ...;
    WATCH_SHAPE_AT(v, world);                 // the position of outVertices[v]
    outVertices[v].clipPosition = mul(scene.viewProj, float4(world, 1.0));
}
```

- A `float3` is a point. A `float4` is divided by its w, so a clip position
  shows as the mesh in normalised device coordinates: what is drawn lies in
  the box from -1 to 1 across and 0 to 1 deep, y pointing down. A `float2`
  lies flat at z = 0.
- A vertex for which the watch did not run is left out, with its triangles.
  In a mesh shader it stays where the shader put it.
- In a mesh shader the values of a `WATCH_SHAPE_AT` are kept for each run of
  the shader like those of any watch there; only the shape is for each vertex.
- In a fragment or compute shader, or a shader that traces rays, there is no
  mesh to draw: `WATCH_SHAPE` is a plain watch there, and gpuspy says so.
- Culling, depth and wireframe apply to a shape as they do to the mesh.
- Each shape is one more draw of the mesh every frame.

## Meshes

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

Textures are inputs like any other, see [Inputs](#inputs). Changing the mesh in
the project file reloads it in the window.

### Several objects

A list draws several meshes in one pass, each put in place by its own
`"model"`:

```json
"mesh": [
  { "mesh": "chessboard.glb", "model": { "fit": false } },
  { "mesh": "sphere", "model": { "position": [-1.6, 0.5, 0.8], "scale": 0.5 } },
  { "mesh": "cube",   "model": { "position": [1.8, 0.4, -0.6], "rotateY": 30, "scale": 0.4 } }
]
```

- They are made into one mesh when the project loads, so the pass draws them
  in one go and everything else (watches, shapes, what later passes read,
  rays, `check`) works as for one mesh.
- Each vertex has an `object` attribute, 0 for the first object, by which the
  shader tells them apart: `float object : OBJECT` among the vertex inputs,
  handed on as `nointerpolation float` and read as `uint(round(object))`. A
  single mesh is object 0, so such a shader runs on one too.
- An object's model has `position`, `rotate`, `rotateY`, `scale` and `fit`.
  Each is put in place once; `"spinY"` and the pass's own `"model"` move all
  of them together. A file is fitted to the size of the default shapes unless
  its model says `"fit": false`; the list as a whole is not fitted again.
- In the window, **Add an object** in the mesh list adds a shape or a file of
  the project's folder in front of the camera, and **Objects** below it moves,
  turns, scales and removes each one, written to the project file when the
  drag ends. A pass that takes the project's mesh changes the project's, so
  every pass drawing it gets the object.

## Inputs

Each entry under `"inputs"` in the project file gives one shader input its
value. `gpuspy inspect` lists the inputs a shader has.

| Written as | What the shader gets |
|---|---|
| `0.5`, `[1.0, 0.95, 0.9, 1.0]` | Those numbers. A matrix is written row by row. |
| `"@time"` | A value gpuspy computes every frame: `@time`, `@deltaTime`, `@frame`, `@resolution`, `@model`, `@view`, `@proj`, `@viewProj`, `@modelViewProj`, `@invViewProj`, `@cameraPosition`, `@meshletCount`. With several passes, `"@shadow.viewProj"` is that of the pass `shadow`. |
| `"=sin(time * 2) * 0.5 + 0.5"` | A formula, worked out every frame. In a list, each component can be a number or a formula: `["=cos(time)", "=sin(time)", 0]`. |
| `"#ff8800"`, `"#ff8800cc"` | A colour as an image editor shows it, for a `float3` or `float4`. The shader gets linear values, the alpha unchanged. |
| `"checker"` | A built-in texture: `white`, `black`, `checker` or `uv`. |
| `"wood.png"` | An image file, relative to the project file. |
| `"#ff8800"` on a texture | A texture of that one colour. |
| `{ "gradient": ["#000000", "#ff8800", "#ffffff"] }` | A texture 256 pixels wide that runs through the colours from left to right, evenly spaced. |
| `"scene.color"`, `"scene.depth"` | What the pass `scene`, listed earlier, drew. |
| `[[1, 0, 0], [0, 1, 0]]`, `"@mesh.vertices"` on a `StructuredBuffer` | A list of values, or part of a mesh: see [Buffers](#buffers). |
| `"@mesh"`, `[{ "mesh": "sphere" }, ...]` on a `RaytracingAccelerationStructure` | What rays can hit: see [Ray queries](#ray-queries). |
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

### Buffers

A `StructuredBuffer<T>` is a list of values. It gets numbers written out in
the project file, one row to an element, or part of a mesh:

```slang
struct Vertex { float3 position; float3 normal; float2 uv; };
StructuredBuffer<Vertex> vertices;   // "@mesh.vertices"
StructuredBuffer<uint>   indices;    // "@mesh.indices"
StructuredBuffer<float3> palette;    // [[1, 0.2, 0.1], [0.1, 1, 0.2]]
```

| Written as | What the buffer holds |
|---|---|
| `[[1, 0.2, 0.1], [0.1, 1, 0.2]]` | Those numbers, as many to an element as it has components. |
| `"@mesh.vertices"` | The vertices of the pass's mesh. Each field of the element gets the mesh attribute it is named for (`position`, `normal`, `uv`, `tangent`, `color`), the way a vertex input does; a field that is left out is left out. |
| `"@mesh.indices"` | The corners of its triangles as places in that list: one to a `uint`, or a triangle to a `uint3`. |
| `"scene.mesh.vertices"` | The same of the mesh of the pass `scene`. |
| `"@mesh.meshlets"`, `"@mesh.meshletVertices"`, `"@mesh.meshletTriangles"` | The mesh cut into meshlets: see [Mesh shaders](#mesh-shaders). |
| `"world.vertices"`, `"world.indices"`, `"world.objects"` | The meshes the rays of `world` can hit: see [Ray queries](#ray-queries). |

`gpuspy inspect` shows how many bytes an element takes and where its fields
are in it. A buffer is filled when the project loads and is not written to.

## Several passes

A project can list passes, which run in order, each with a shader, a mesh and
a picture of its own. A later pass reads what an earlier one drew by naming it
as a texture input. The window can [add passes and connect
them](#editing-in-the-window); written by hand it looks like this (shortened
from `examples/passes`):

```json
{
  "size": [512, 512],
  "camera": { "distance": 4.5, "yaw": 35, "pitch": 25 },
  "passes": [
    { "name": "scene", "shader": "scene.slang", "mesh": "cube",
      "inputs": { "camera.viewProj": "@viewProj", "camera.model": "@model" } },
    { "name": "outline", "shader": "outline.slang", "mesh": "fullscreen",
      "inputs": { "sceneColor": "scene.color", "sceneDepth": "scene.depth" } }
  ]
}
```

Settings outside `"passes"` apply to every pass unless it has its own. A pass
can ask for another pass's built-in values: `"@scene.viewProj"`.

[`examples/toon`](examples/toon) has seven passes, each a step to look at in
the window:

| Pass | Draws | Reads |
|---|---|---|
| `shadow` | The teapot seen from the light, whose camera this pass's is. | |
| `scene` | Banded light, a hard highlight and a rim, at twice the final size, in floats. | `shadow.depth`, `@shadow.viewProj`, `@shadow.proj`, `@shadow.cameraPosition` |
| `normals` | Which way each pixel faces, and which part of the teapot it is of. | |
| `bright` | What is brighter than a threshold, at half the size. | `scene.color` |
| `blurX`, `blurY` | That blurred across, then down: one shader, two passes. | `bright.color`, then `blurX.color` |
| `final` | Outlines where distance, facing or part jump, the glow, tone mapping. | `scene.color`, `scene.depth`, `normals.color`, `blurY.color`, `@scene.proj` |

## Tessellation

A shader with a `[shader("hull")]` and a `[shader("domain")]` entry point
between its vertex and its fragment shader is tessellated: every triangle of
the mesh is a patch that the hull shader says how finely to cut, and the
domain shader places each vertex that comes out. `examples/tessellation` cuts
a plane of 128 triangles finer where the camera is near; press `W` in the
window to see the triangles.

![The tessellation example as wireframe: small triangles near the camera, larger ones far away](docs/window-tessellation.png)

- The hull shader takes `InputPatch<..., 3>`: the three corners of a triangle
  of the mesh. Its `[domain(...)]`, `[partitioning(...)]` and the rest are as
  in any Slang or HLSL hull shader. `[outputtopology("triangle_cw")]` is the
  winding that faces the camera with `"cull": "back"`.
- Watches work in the domain and the fragment shader. In the vertex and the
  hull shader of a tessellated shader they do not yet, and gpuspy says so;
  the domain shader gets the control points and the patch constants as
  inputs, so what the hull shader decided can be watched there.
- A position watched with `WATCH_SHAPE` in the domain shader gets a picture
  of the tessellated mesh drawn there, see [Shapes](#shapes).
- The device has to support tessellation. MoltenVK on macOS is expected to.

## Geometry shaders

A `[shader("geometry")]` entry point runs between the vertex shader (or the
domain shader, with tessellation) and the fragment shader. It gets each
triangle whole and appends what it wants drawn: the same triangle moved,
several, lines, points, or nothing. `examples/geometry` moves the triangles of
a sphere apart and outlines them.

![The geometry example in the window: a sphere whose triangles come apart in bands, with the watches of the geometry shader](docs/window-geometry.png)

```slang
[shader("geometry")]
[maxvertexcount(3)]
void geometryMain(triangle Corner input[3], inout TriangleStream<GeometryOutput> stream)
{
    float3 normal = normalize(cross(input[1].position - input[0].position,
                                    input[2].position - input[0].position));
    WATCH_AS("face normal", normal);   // the same for the whole triangle
    for (uint i = 0; i < 3; i++)
    {
        GeometryOutput output = ...;
        WATCH_AS("corner", output.corner); // one for each vertex, blended across
        stream.Append(output);
    }
}
```

- It takes `triangle ... input[3]`: gpuspy hands a mesh over as triangles. It
  can append to a `TriangleStream`, a `LineStream` or a `PointStream`.
- A vertex takes along what was watched up to the moment it is appended. A
  watch shows on a triangle if it ran before the triangle's first vertex was
  appended; one that runs for each vertex is blended across like any float.
- Watches work in the geometry and the fragment shader. In the stages before
  a geometry shader they do not yet, and gpuspy says so; the geometry shader
  gets the vertices as inputs, so what they hold can be watched there.
- A position watched with `WATCH_SHAPE` gets a picture of what the geometry
  shader appends, each vertex where the watch had it then, see
  [Shapes](#shapes).
- The device has to have geometry shaders. Metal has none, so MoltenVK on
  macOS cannot run these.

## Mesh shaders

A `[shader("mesh")]` entry point stands in for the vertex shader and
everything else before the fragment shader. Nothing is handed to it: it reads
what it wants from [buffers](#buffers) and writes vertices and triangles, up
to a fixed number each time it runs. A `[shader("amplification")]` entry
point, a task shader, can run before it and decide how many mesh shaders to
start, or none. `examples/meshlets` draws a sphere that way and leaves out
what is above a moving cut.

![The meshlets example in the window: a sphere in patches of different colours, with the two shapes in the list and the watches of the mesh shader for the patch under the pointer](docs/window-meshlets.png)

gpuspy cuts the pass's mesh into **meshlets**, patches of triangles small
enough for one run of the mesh shader, and offers them as buffers:

```slang
struct Meshlet
{
    uint   firstVertex, vertexCount;     // where its vertices are in meshletVertices
    uint   firstTriangle, triangleCount; // where its triangles are in meshletTriangles
    float3 centre;                       // a sphere around it, as the mesh was made
    float  radius;
};

StructuredBuffer<Vertex>  vertices;         // "@mesh.vertices"
StructuredBuffer<Meshlet> meshlets;         // "@mesh.meshlets"
StructuredBuffer<uint>    meshletVertices;  // "@mesh.meshletVertices": which vertex of the mesh each one is
StructuredBuffer<uint>    meshletTriangles; // "@mesh.meshletTriangles": corners a, b, c as a | b << 8 | c << 16

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void meshMain(in payload Payload sent,   // or uint3 id : SV_DispatchThreadID, without a task shader
              OutputVertices<VertexOutput, 64> outVertices,
              OutputIndices<uint3, 124> outTriangles,
              OutputPrimitives<TriangleOutput, 124> outPerTriangle)
{
    Meshlet meshlet = meshlets[sent.meshlet];
    SetMeshOutputCounts(meshlet.vertexCount, meshlet.triangleCount);
    WATCH_AS("triangles", meshlet.triangleCount);
    ...
}
```

- **How large a meshlet is** comes from the mesh shader: as many vertices and
  triangles as its outputs hold (64 and 124 above), at most 256 vertices.
  `"meshlets": { "vertices": 32, "triangles": 60 }` in the project file asks
  for smaller ones. `"@meshletCount"` is how many there are.
- **How often it runs.** With a task shader, a draw starts one thread of it
  for each meshlet, in as many groups as that takes with its `[numthreads]`;
  the last group can reach past the last meshlet, so compare with
  `@meshletCount`. Without one, the mesh shader runs once for each meshlet
  and `SV_DispatchThreadID` (or `SV_GroupID`, with more threads than one)
  says which. `"groups": 40` in the project file starts that many groups
  instead.
- **Watches in the mesh shader are kept for each run of it.** Every triangle
  a run made shows what the watches held when the run ended, so a value that
  is the same for the whole meshlet is the thing to watch: its number, its
  sizes, what the task shader sent. For a value of each vertex, give it to
  the fragment shader and watch it there.
- `WATCH_SHAPE_AT(v, x)` says that `x` is the position of vertex `v`, and
  gets a picture of the meshlets drawn there, see [Shapes](#shapes).
- A watch in the task shader does not work yet, and gpuspy says so. What the
  task shader decided can be sent along in the payload and watched in the
  mesh shader; of a meshlet that was left out there is nothing to show.
- An output for each triangle (`OutputPrimitives`) arrives in the fragment
  shader as an input like any other: gpuspy tells Vulkan which ones those
  are.
- `"wireframe"` and `"cull"` work as with a vertex shader. A mesh shader
  cannot be mixed with a vertex, hull, domain or geometry shader.
- The device has to have mesh shaders (`VK_EXT_mesh_shader`). MoltenVK on
  macOS has none.

## Ray queries

A fragment or compute shader can trace rays itself. It declares a
`RaytracingAccelerationStructure` and the project file says what is in it: a
list of meshes, each with a `"model"` that places it the way a pass's does
(shortened from `examples/rays`):

```json
"inputs": {
  "camera.invViewProj": "@invViewProj",
  "camera.position": "@cameraPosition",
  "world": [
    { "mesh": { "shape": "plane", "size": 40 } },
    { "mesh": { "shape": "sphere", "radius": 1 }, "model": { "position": [-1.4, 1, -0.4] } },
    { "mesh": { "shape": "cube", "size": 1.4 },
      "model": { "position": [1.7, 0.7, -0.2], "rotateY": 20, "spinY": 40 } }
  ]
}
```

```slang
RaytracingAccelerationStructure world;

RayQuery<RAY_FLAG_NONE> query;
query.TraceRayInline(world, RAY_FLAG_NONE, 0xff, ray);
while (query.Proceed()) {}
if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    float distance = query.CommittedRayT();
    uint  object   = query.CommittedInstanceIndex(); // its place in the list
    WATCH(distance);
}
```

![The rays example in the window: two spheres and a cube on a mirroring checkered ground, with the watches of the fragment shader](docs/window-rays.png)

- An entry of the list is a mesh of its own (`{ "mesh": ..., "model": ... }`,
  a built-in shape or a file), `"@mesh"` for the mesh the pass draws, where
  its model puts it, or `"<pass>.mesh"` for that of another pass. One entry
  can stand without the list. With no input at all, the rays of a pass that
  draws a mesh can hit that mesh: enough for a model to shadow itself.
- Meshes move with their models (`"spinY"`, or the Model rows in the window).
- Triangles are hit from either side unless the ray's flags say otherwise.
  All of them are opaque.
- The normal, the uv or anything else of the mesh where a ray hit comes from
  [buffers](#buffers) that hold the same meshes: `"world.vertices"` (all their
  vertices, one mesh after the other), `"world.indices"` (the corners of all
  their triangles, as places in that list) and `"world.objects"` (for each
  mesh four `uint`s: its first index, how many, its first vertex, how many).
  The corners of the triangle a ray hit are then
  `indices[objects[query.CommittedInstanceIndex()].firstIndex + query.CommittedPrimitiveIndex() * 3]`
  and the two after it, and `query.CommittedTriangleBarycentrics()` says how
  near the hit is to the second and the third. The example makes its normals
  this way.
- `CommittedGetIntersectionTriangleVertexPositions()` works on devices with
  `VK_KHR_ray_tracing_position_fetch`.
- `@invViewProj` turns a place in the picture back into the world, for the ray
  through a pixel.
- The device has to have `VK_KHR_ray_query`; gpuspy says so when it has not.

## Ray tracing shaders

Rays can also have shaders of their own. A pass whose shader has a
`[shader("raygeneration")]` entry point runs that once for every pixel of its
`"size"`, and what a ray it traces does next runs another shader: a
`[shader("closesthit")]` one for the nearest thing it hit, a
`[shader("miss")]` one when it hit nothing, a `[shader("anyhit")]` one that
can let it pass through. `examples/raytracing` has all four:

![The raytracing example in the window: a sphere, a mirror ball and a cube full of holes on a checkered floor, with the watches of the ray generation and closest hit shaders for a pixel in the mirror](docs/window-raytracing.png)

```slang
RaytracingAccelerationStructure world;   // what the rays can hit
RWTexture2D<float4> picture;             // the pass's picture

struct Payload { float3 colour; float distance; };

[shader("raygeneration")]
void rayMain()
{
    uint2 pixel = DispatchRaysIndex().xy;
    RayDesc ray = ...;                   // through the pixel, with @invViewProj
    Payload payload = { float3(0), -1 };
    TraceRay(world, RAY_FLAG_NONE, 0xff, 0, 0, 0 /* which miss shader */, ray, payload);
    WATCH_AS("distance", payload.distance);
    picture[pixel] = float4(payload.colour, 1);
}

[shader("miss")]
void skyMiss(inout Payload payload) { payload.colour = float3(0.4, 0.6, 0.9); }

[shader("closesthit")]
void solidHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    uint object = InstanceIndex();       // its place in the list
    WATCH(object);
    payload.colour   = ...;
    payload.distance = RayTCurrent();
}
```

```json
"inputs": {
  "world": [
    { "mesh": { "shape": "plane", "size": [12, 12] } },
    { "mesh": "sphere", "model": { "position": [0, 1, -1] }, "hit": "mirrorHit" },
    { "mesh": "cube", "model": { "spinY": 30 }, "anyHit": "holesAnyHit" }
  ]
}
```

- **Which shader runs.** There is one ray generation shader. Miss shaders are
  numbered in the order they are in the file, and `TraceRay` says which one
  it wants. An object of the list names its closest hit shader with `"hit"`
  and its any hit shader with `"anyHit"`; without `"hit"` it gets the first
  closest hit shader of the file, without `"anyHit"` none, and its triangles
  are opaque. The two offsets `TraceRay` takes for hit shaders stay 0.
  `gpuspy inspect` lists the shaders and the numbers.
- **What rays can hit** is listed as for [ray queries](#ray-queries). A pass
  that traces rays draws no mesh, so there is no `"@mesh"`; `"<pass>.mesh"`
  is the mesh of a pass that draws one, and gets the first closest hit
  shader. The same buffers (`"world.vertices"`,
  `"world.indices"`, `"world.objects"`) give the normal at a hit, with
  `InstanceIndex()`, `PrimitiveIndex()` and the barycentrics a hit shader is
  handed.
- **Watches are kept for the pixel a ray was launched for**, in every one of
  these shaders: `DispatchRaysIndex()` is the same all the way down. A watch
  in a hit or miss shader has a value at the pixels whose rays ran it. When
  a ray bounces, the same shader can run again for the same pixel, and the
  value that stays is the last one written: in the picture above, the
  pointer is on the cube as the mirror ball shows it, and `object` is the
  cube's 3, written by the mirrored ray's hit. An any hit shader runs for
  hits that turn out not to be the nearest, too.
- **A hit shader can trace rays itself**, for a shadow or a mirror.
  `"rayDepth"` in the project file says how deep that goes: 1 for rays from
  the ray generation shader alone, 2 when their hit shaders trace, 3 (what a
  pass gets without it, where the device goes that deep) when those rays'
  hit shaders trace again. Tracing
  deeper than that is an error the device need not report.
- The picture is the `RWTexture2D` of floats the ray generation shader
  writes, with the rules of a [compute shader's](#compute-shaders): `rgba32f`
  unless told otherwise, cleared to the `"clearColor"`, no depth, read by
  later passes as `"<pass>.color"`. `"camera"` matters as far as the shader
  uses `@invViewProj` and `@cameraPosition`; the window's camera moves those.
- Intersection shaders (shapes that are not triangles) and callable shaders
  are not there yet, and gpuspy says so.
- The device has to have `VK_KHR_ray_tracing_pipeline`. MoltenVK on macOS
  has not.

## Compute shaders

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

## License

MIT, see [LICENSE](LICENSE). The libraries in `third_party/` keep their own
licenses, listed in [third_party/NOTICES.md](third_party/NOTICES.md).
