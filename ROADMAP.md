# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **The wait for the GPU.** On an RTX 5090 (Linux) the window showed 4.4 ms
  per frame for `examples/vertex`, `examples/inputs` and `examples/compute`
  alike, of which the GPU worked for 0.3 ms (draws 0.02 to 0.04 ms, statistics
  0.25 to 0.29 ms) and the rest was `submit and wait`. The same 4 ms whatever
  the frame holds points at the wait itself, so `Gpu::endCommands` now asks
  whether the frame is done for up to 2 ms before it sleeps. Not yet measured
  on that machine: if `submit and wait` there is still 4 ms, the time goes
  somewhere else (run `gpuspy check`, which has no window, to rule out the
  display), and the polling can come out again.
- **Statistics are most of the GPU's work** in those measurements, about
  0.25 ms for five 512x512 watches. Only worth a look once the wait is gone.

## Watches

- **Shapes.** A position watched with `WATCH_SHAPE` in the vertex, domain,
  geometry or mesh shader is shown as the mesh drawn where it puts it (see
  the README). Left out: a grid and axes to tell where the origin is; the
  camera shapes are seen with in the project file (the window has one,
  `gpuspy run` uses the pass's); shapes from the stages before the last one
  (the vertex shader of a tessellated or a geometry shader pass), which
  cannot watch at all yet; in a mesh shader, values of a watch for each
  vertex and not only its shape.
- **Vertices that never reach the screen.** A watch in the vertex shader is
  carried to the pixels as extra vertex outputs, so it only shows vertices of
  visible triangles. A vertex whose position turns into NaN makes its triangles
  vanish and takes its watches with it, which is the case one most wants to
  catch. Seeing those needs the values kept per vertex (a storage buffer
  written by the vertex shader) and statistics over vertices next to those
  over pixels.

## Compute shaders

A pass can run a compute shader over a grid and write one picture (see the
README). Not there yet:

- **Buffers.** `RWStructuredBuffer` and friends, for particles and the like,
  with watches shown per element rather than per cell.
- **State from the frame before.** A simulation needs last frame's result as
  this frame's input. Today any frame can be rendered at any time because it
  depends on its number alone; with state, frame N needs every frame before it.
- **More than one image, other formats.** One `RWTexture2D` of floats per
  pass, rgba32f or rgba8.
- **A third dimension.** The grid is x and y; threads with z above 0 run but
  keep no watches.

## More shader stages

A pass runs a vertex and a fragment shader, with a hull and a domain shader
and a geometry shader between them if the shader has them; or a mesh shader,
with a task shader if it has one, and a fragment shader; or a compute shader;
or shaders that trace rays (ray generation, miss, closest hit, any hit). A
fragment or compute shader can trace rays itself. All five steps that were
planned are done; what each left out is what remains:

1. **Tessellation** (hull and domain shader): done, see the README. Left out:
   - Watches in the vertex and the hull shader of a tessellated shader. The
     hull shader's would be per patch, carried through the patch constants.
   - Patches other than the mesh's triangles: quads for the built-in plane,
     or control points from a file.
2. **Ray queries**: done, see the README. Left out:
   - Triangles that are not opaque (any-hit decisions in the shader's loop
     work, but no mesh can be marked as needing them).
   - Textures of the meshes that are hit: a list of objects has no materials.
3. **Geometry shader**: done, see the README. Left out:
   - Watches in the stages before it.
   - Inputs other than triangles (points, lines, adjacency), which need the
     mesh drawn as something else.
4. **Mesh and task shaders**, with buffers as inputs: done, see the README.
   Left out:
   - Watches in the task shader, and watches of a meshlet the task shader
     left out. Both need values kept per meshlet rather than per pixel, like
     the vertices that never reach the screen under Watches.
   - Watches for each vertex a mesh shader writes: they are kept for each run
     of it.
   - Better meshlets. Triangles are grouped along a curve through space,
     which keeps them near each other but leaves ragged edges; there are no
     cones for culling what faces away, and no levels of detail.
   - Buffers a shader writes to.
5. **The ray tracing pipeline** (ray generation, miss, closest hit, any hit):
   done, see the README. Left out:
   - Intersection shaders, for shapes that are not triangles, and callable
     shaders.
   - A value for each bounce: a watch keeps the last one written for a pixel.
   - Hit shaders for the `"@mesh"` and `"<pass>.mesh"` entries of a list,
     which get the first closest hit shader; and several rays' worth of hit
     shaders for one object (the offsets `TraceRay` takes).
   - More than one ray generation shader in a file.

MoltenVK on macOS is expected to run tessellation only. None of these has run
on anything but a software renderer (llvmpipe) yet.

## Meshes and textures

- **Textures have no smaller versions of themselves (mipmaps).** A texture
  repeated many times across a large plane flickers where it gets smaller than
  a pixel. `examples/water` fades its ripples with distance for that reason.
- **More shapes** (cylinder, cone, torus) and editing a shape's size and
  segments in the window, which today takes a change to the project file.

## Editing in the window

The window writes the project file: passes, shaders, meshes and where each
input gets its value (see the README). Not there yet:

- **The other settings of a pass**: its size, colour format, clear colour,
  culling, `"shape"`, meshlets and groups, and the size and segments of a
  shape; and those of the project: frames and fps. Still typed in the file.
- **Inputs that are lists**: buffers, and what rays hit beyond one mesh,
  are shown as written and changed with *type a value...*.
- **Redo**, and duplicating a pass.
- **A project that does not load** can only be undone, not edited, in the
  window: the editor needs the shaders compiled to know their inputs.
- An `"inputs"` object whose every input is taken out loses the comments
  inside it.

## Releases

- **The Windows and macOS windows have not been opened by anyone yet.** The
  workflow builds all three archives (Windows with Visual Studio's
  compiler) and starts each packaged program once, which compiles a shader
  but opens no window.
- **Left out:** a Mac with an Intel processor, Linux and Windows on ARM; a
  signed and notarised program for macOS; the validation layer in the
  archive.
- **Windows as a place to work on gpuspy.** The Makefile and the README's
  build steps are for Linux and macOS.

## Looked at and left alone

- **Reducing the statistics a second time on the GPU.** The statistics shader
  writes one entry per image row and watch (96 bytes) and the CPU merges them.
  Reading and merging takes 0.02 ms for 512 rows of five watches and 0.16 ms
  for 4096 rows, so a second pass on the GPU has nothing to win. Worth another
  look only if `read` in the timing turns out large on some device.
