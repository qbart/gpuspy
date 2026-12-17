# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **Measure a frame on a real GPU.** `gpuspy check <project.json>` ends with how
  long a frame takes the way the window renders it and where the time goes: on
  the CPU (recording, waiting for the GPU, reading the results) and on the GPU
  (each pass, the statistics). The window shows the same under "Loaded".
  The last figure from an RTX 5090 is 4.6 ms per frame for `examples/mesh`
  (512x512, five watches), taken when every pass and its statistics still had a
  submit and a wait of their own. Since then a frame is one submit
  (`Session::render`) and the pictures ride in the frame the window draws
  anyway; that has only been timed on a software renderer, where drawing is
  nearly all of the frame. What to do next depends on that measurement.

## Watches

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

## Looked at and left alone

- **Reducing the statistics a second time on the GPU.** The statistics shader
  writes one entry per image row and watch (96 bytes) and the CPU merges them.
  Reading and merging takes 0.02 ms for 512 rows of five watches and 0.16 ms
  for 4096 rows, so a second pass on the GPU has nothing to win. Worth another
  look only if `read` in the timing turns out large on some device.
