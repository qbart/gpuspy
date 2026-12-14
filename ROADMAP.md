# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **Find out where the remaining frame time goes.** The window no longer copies
  every watch to the CPU each frame: statistics and pictures are computed on
  the GPU (`src/inspect.cpp`, `shaders/gpuspy_inspect.slang`) and only the pixel
  under the mouse is read back. On an RTX 5090, `examples/mesh` (512x512, five
  watches) went from 9.2 ms to 4.6 ms per frame, with the pictures taking under
  0.1 ms. The 4.6 ms covered drawing the pass and its statistics, each with a
  submit and a wait of its own.
  Since then a step is one submit: every pass, the statistics of all of them
  and the pixel under the mouse are recorded into one command buffer and waited
  for once (`Session::render`), and the pictures are recorded into the frame
  the window draws anyway, which nothing waits for. This has not been measured
  on the RTX 5090 yet; the "render" line in the window's side panel is the
  number to compare with 4.6 ms. What is left after that is the drawing and
  the statistics themselves, and has not been broken down.
- **Statistics rows.** The statistics shader writes one entry per image row and
  watch (96 bytes) and the CPU merges them. A second reduction step on the GPU
  would shrink that readback for tall images with many watches.
- `gpuspy run` and `gpuspy live` still read every pixel back, because they write
  every value to disk.
